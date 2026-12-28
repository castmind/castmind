"""Temporally safe case evidence and calibrated reusable SI experience."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING
import re
from statistics import fmean, median, pstdev

from castmind.context_tools import axis_epoch
from castmind.schema_codec import validate
from castmind.contract import frozen_tool_schemas, make_si_envelope
from castmind.si.quality_ledger import QualityLedger
from castmind.si.living_wiki import LivingWikiStore
from castmind.si.cast_by_case_kernel import SixAngleCaseEngine, extract_task_features


EMPTY_NO_RETRY_HINT = ('No eligible in-domain SI cases or reasoning experience exist for this domain/dataset. '
                       'Do NOT call retrieve_cases or query_reasoning_experience again; proceed directly using '
                       'read_context, analyze_series, and anchor C0.')

if TYPE_CHECKING:
    from castmind.si.amem_case_memory import TriViewCaseMemory


@dataclass
class CaseRecord:
    case_id: str
    anchor_model: str
    origin_time: str | int
    target_end_time: str | int
    domain: str = 'general'
    dataset: str = field(default='unknown', kw_only=True)
    entity_id: str = ''
    context_tags: list[str] = field(default_factory=list)
    context_summary: str = ''
    history_stats: dict = field(default_factory=dict)
    anchor_values: list[float] = field(default_factory=list)
    actual_values: list[float] = field(default_factory=list)
    residuals: list[float] = field(default_factory=list)
    cluster_id: str = ''
    event_group_id: str = ''
    metadata: dict = field(default_factory=dict)
    history_values: list[float] = field(default_factory=list, kw_only=True)
    anchor_q10: list[float] = field(default_factory=list, kw_only=True)
    anchor_q90: list[float] = field(default_factory=list, kw_only=True)
    known_context: dict = field(default_factory=dict, kw_only=True)

    def __post_init__(self):
        if not self.residuals and self.actual_values and self.anchor_values:
            if len(self.actual_values) != len(self.anchor_values):
                raise ValueError('actual and anchor lengths differ')
            self.residuals = [y - c for y, c in zip(self.actual_values, self.anchor_values)]
        if not all(_finite(x) for x in self.residuals):
            raise ValueError('residuals must be finite numbers')


def _finite(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _tokens(value):
    return set(re.findall(r'\w+', str(value).lower()))


def _expanded_tokens(value):
    tokens = _tokens(value)
    return tokens | {part for token in tokens for part in token.split('_') if part}


def _stats(values):
    values = [x for x in values if _finite(x)]
    if not values:
        return {}
    n = len(values)
    center = (n - 1) / 2
    denom = sum((i - center) ** 2 for i in range(n))
    return dict(mean=fmean(values), std=pstdev(values),
                trend_slope=sum((i - center) * x for i, x in enumerate(values)) / denom if denom else 0,
                zero_diff_rate=sum(a == b for a, b in zip(values, values[1:])) / max(1, n - 1))


def _fingerprint(task, workbench, query):
    # Only observed history, context descriptors and the anchor enter retrieval.
    contexts = _get(task, 'contexts', [])
    text = [( _get(c, 'name', ''), _get(c, 'kind', ''),
              _get(c, 'brief', ''), _get(c, 'summary', '')) for c in contexts]
    history = _get(task, 'history', [])
    if isinstance(history, dict):
        history = history.get('values', [])
    anchor = _get(workbench, 'c0', _get(workbench, 'C0', []))
    if not anchor and not isinstance(workbench, dict) and callable(getattr(workbench, 'get', None)):
        try:
            anchor = workbench.get('C0')
        except (KeyError, ValueError):
            anchor = []
    if not isinstance(anchor, (list, tuple)):
        anchor = _get(anchor, 'values', [])
    stats = _stats(history)
    stats.update(_get(task, 'history_stats', {}) or {})
    stats.update({'anchor_' + k: v for k, v in _stats(anchor).items()})
    return _tokens((text, query or '', _get(task, 'domain', ''),
                    _get(task, 'context_summary', ''))), stats


def _similarity(a, b):
    keys = [k for k in a.keys() & b.keys() if _finite(a[k]) and _finite(b[k])]
    return fmean(1 / (1 + abs(a[k] - b[k]) / max(abs(a[k]), abs(b[k]), 1e-9))
                 for k in keys) if keys else 0


def _finding(ids, shows, guidance, confidence, hint=None):
    result = dict(source_ids=ids, what_it_shows=shows,
                  transferable_guidance=guidance, confidence=confidence)
    if hint is not None:
        result['quant_hint'] = hint
    return result


def _quantile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo)


def _case_epoch(value, kind):
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = axis_epoch(value, kind)
        return parsed if _finite(parsed) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _task_cutoff_epoch(task):
    axis = _get(task, 'axis', {})
    origin = _get(task, 'origin_epoch', _get(task, 'origin_time', axis.get('origin_time')))
    if origin is None:
        origin = (axis.get('history') or [None])[-1]
    return _case_epoch(origin, axis.get('kind', 'index'))


class TemporalCaseStore:
    def __init__(self, anchor_model='chronos3_base', *, feature_weights=None,
                 cast_by_case_store=None, si_version='exp_v0', living_wiki=None,
                 living_wikis=None, embeddings=None, retrieval_mode='cast_by_case',
                 amem_memory: TriViewCaseMemory | None = None, text_embed_fn=None):
        self.anchor_model = anchor_model
        self.si_version = si_version
        self.cast_by_case_store = cast_by_case_store
        self.living_wiki = living_wiki
        self.living_wikis = dict(living_wikis or {})
        self.embeddings = dict(embeddings or {})
        self.retrieval_mode = 'amem_triview' if amem_memory is not None else retrieval_mode
        self.amem_memory = amem_memory
        self.text_embed_fn = text_embed_fn
        self._cases = {}
        self._retired_ids = set()
        self._cluster_assignments = {}
        self.feature_weights = dict(lexical=1.0, domain=0.8, dataset=0.4, entity=1.0, history=1.0, residual=0.25)
        self.update_storage_config(feature_weights=feature_weights)

    @property
    def cases(self):
        return list(self._cases.values())

    def add_case(self, case):
        case = case if isinstance(case, CaseRecord) else CaseRecord(**case)
        self._cases[case.case_id] = case

    def update_storage_config(self, *, feature_weights=None, cluster_assignments=None,
                              retired_ids=None, si_version=None):
        if feature_weights is not None:
            if not all(_finite(v) and v >= 0 for v in feature_weights.values()):
                raise ValueError('feature weights must be finite and nonnegative')
            self.feature_weights.update(feature_weights)
        if cluster_assignments is not None:
            self._cluster_assignments.update(cluster_assignments)
            for cid, cluster in cluster_assignments.items():
                if cid in self._cases:
                    self._cases[cid].cluster_id = cluster
        if retired_ids is not None:
            self._retired_ids = set(retired_ids)
        if si_version is not None:
            self.si_version = si_version

    def export_slice(self, *, domains=None, datasets=None):
        domains = {domains} if isinstance(domains, str) else domains
        datasets = {datasets} if isinstance(datasets, str) else datasets
        store = TemporalCaseStore(self.anchor_model, si_version=self.si_version,
                                  feature_weights=copy.deepcopy(self.feature_weights),
                                  living_wiki=copy.deepcopy(self.living_wiki),
                                  living_wikis=copy.deepcopy(self.living_wikis),
                                  embeddings=copy.deepcopy(self.embeddings),
                                  retrieval_mode=self.retrieval_mode, text_embed_fn=self.text_embed_fn)
        for case in self._cases.values():
            if ((domains is None or case.domain in domains)
                    and (datasets is None or case.dataset in datasets)):
                store.add_case(copy.deepcopy(case))
        store._cluster_assignments = copy.deepcopy({
            cid: cluster for cid, cluster in self._cluster_assignments.items() if cid in store._cases})
        store._retired_ids = self._retired_ids & store._cases.keys()
        if self.amem_memory is not None:
            store.amem_memory = copy.deepcopy(self.amem_memory)
            memory = store.amem_memory
            memory.notes = {cid: n for cid, n in memory.notes.items()
                            if (domains is None or n.domain in domains)
                            and (datasets is None or n.dataset in datasets)}
            memory.links = [link for link in memory.links
                            if link.src_id in memory.notes and link.dst_id in memory.notes]
            for record in memory.evolution_log:
                record['updated_case_ids'] = [cid for cid in record['updated_case_ids'] if cid in memory.notes]
        return store

    def mount(self, other_store):
        if self.anchor_model != other_store.anchor_model:
            raise ValueError('anchor models must match')
        incoming = other_store.amem_memory
        if incoming is not None and self.amem_memory is not None and (
                incoming.branch_weights != self.amem_memory.branch_weights):
            raise ValueError('A-Mem branch weights must match')
        cases = copy.deepcopy(other_store._cases)
        self._cases.update(cases)
        assignments = copy.deepcopy(other_store._cluster_assignments)
        self._cluster_assignments.update(assignments)
        for cid in cases:
            if cid in self._cluster_assignments:
                self._cases[cid].cluster_id = self._cluster_assignments[cid]
        self._retired_ids.update(other_store._retired_ids)
        if other_store.living_wiki is not None:
            if self.living_wiki is not None and self.living_wiki.domain == other_store.living_wiki.domain:
                self.living_wiki.mount(other_store.living_wiki)
            else:
                self.living_wiki = copy.deepcopy(other_store.living_wiki)
        for domain, wiki in other_store.living_wikis.items():
            if domain in self.living_wikis:
                self.living_wikis[domain].mount(wiki)
            else:
                self.living_wikis[domain] = copy.deepcopy(wiki)
        self.embeddings.update(copy.deepcopy(other_store.embeddings))
        self.retrieval_mode = other_store.retrieval_mode
        if incoming is not None:
            if self.amem_memory is None:
                self.amem_memory = copy.deepcopy(incoming)
            else:
                memory = self.amem_memory
                memory.notes.update(copy.deepcopy(incoming.notes))
                memory.links = [link for link in memory.links
                                if link.src_id not in incoming.notes and link.dst_id not in incoming.notes]
                memory.links.extend(copy.deepcopy(incoming.links))
                memory.evolution_log.extend(copy.deepcopy(incoming.evolution_log))
            self.text_embed_fn = other_store.text_embed_fn
        return len(cases)

    def save_amem_json(self, path):
        if self.amem_memory is None:
            raise ValueError('No A-Mem memory attached')
        self.amem_memory.save_json(path)

    def load_amem_json(self, path):
        from castmind.si.amem_case_memory import TriViewCaseMemory
        memory = TriViewCaseMemory.load_json(path)
        if memory.anchor_model != self.anchor_model:
            raise ValueError('anchor models must match')
        self.amem_memory = memory
        self.retrieval_mode = 'amem_triview'
        return memory

    def save_jsonl(self, path):
        Path(path).write_text(''.join(json.dumps(asdict(c), allow_nan=False) + '\n'
                                     for c in self.cases), encoding='utf-8')

    @classmethod
    def load_jsonl(cls, path, anchor_model='chronos3_base'):
        store = cls(anchor_model)
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if line.strip():
                store.add_case(json.loads(line))
        return store

    def _eligible_cases(self, task, anchor_model, quality_ledger=None):
        axis = _get(task, 'axis', {})
        kind = axis.get('kind', 'index')
        origin = _get(task, 'origin_epoch', _get(task, 'origin_time', axis.get('origin_time')))
        if origin is None:
            origin = (axis.get('history') or [None])[-1]
        cutoff = _task_cutoff_epoch(task)
        if cutoff is None:
            return []
        records = list(self.cases)
        bridge = self.cast_by_case_store
        if bridge is not None:
            external = bridge.query_before(origin) if callable(getattr(bridge, 'query_before', None)) else bridge.cases
            if isinstance(external, dict):
                external = external.values()
            names = [f.name for f in fields(CaseRecord)]
            for raw in external:
                try:
                    record = raw if isinstance(raw, CaseRecord) else CaseRecord(**{
                        k: _get(raw, k) for k in names if _get(raw, k) is not None})
                    records.append(record)
                except (ValueError, TypeError):
                    continue
        ledger = quality_ledger or QualityLedger()
        eligible = {}
        for case in records:
            end = _case_epoch(case.target_end_time, kind)
            if (case.anchor_model == anchor_model and case.case_id not in self._retired_ids
                    and not ledger.is_retired(case.case_id, anchor_model)
                    and end is not None and end <= cutoff):
                eligible.setdefault(case.case_id, case)
        return list(eligible.values())

    def inspect_cases(self, task, case_ids, *, anchor_model, quality_ledger=None, living_wikis=None):
        eligible = self._eligible_cases(task, anchor_model, quality_ledger)
        wiki = (self.living_wiki or self.living_wikis.get(_get(task, 'domain', 'general'))
                or (living_wikis or {}).get(_get(task, 'domain', 'general'))
                or self.living_wikis.get('general') or (living_wikis or {}).get('general'))
        inspected = SixAngleCaseEngine(
            eligible, living_wiki=wiki, quality_ledger=quality_ledger,
            anchor_model=anchor_model).inspect_case_detail({c.case_id: c for c in eligible}, case_ids)
        if self.amem_memory is not None:
            memory = self.amem_memory
            cutoff = _task_cutoff_epoch(task)
            visible = {c.case_id for c in eligible}
            for row in inspected:
                note = memory.notes.get(row['case_id'])
                if note is None or cutoff is None or note.target_end_epoch > cutoff:
                    continue
                neighbors = {'same_mechanism': set(), 'contrast_counterexample': set()}
                for link in memory.links:
                    if link.edge_type not in neighbors or note.case_id not in (link.src_id, link.dst_id):
                        continue
                    cid = link.dst_id if link.src_id == note.case_id else link.src_id
                    peer = memory.notes.get(cid)
                    if (peer is not None and cid in visible and peer.anchor_model == anchor_model
                            and peer.domain == note.domain
                            and max(note.target_end_epoch, peer.target_end_epoch) <= link.valid_from_epoch <= cutoff):
                        neighbors[link.edge_type].add(cid)
                row.update(observable_fact_text=note.observable_fact_text,
                           mechanism_value=copy.deepcopy(note.mechanism_value),
                           evolved_tags=note.active_semantic_state(cutoff)[1],
                           same_mechanism_ids=sorted(neighbors['same_mechanism']),
                           contrast_counterexample_ids=sorted(neighbors['contrast_counterexample']))
        inspected_ids = {row['case_id'] for row in inspected}
        return dict(status='ok' if inspected else 'empty', si_version=self.si_version,
                    inspected_cases=inspected,
                    blocked_or_missing=[cid for cid in case_ids if cid not in inspected_ids])

    def synthesize_findings(self, task, workbench, *, query=None, max_findings=3,
                            quality_ledger=None, synthesizer_fn=None, living_wikis=None):
        ledger = quality_ledger or QualityLedger()
        model = _get(workbench, 'anchor_model', self.anchor_model)
        if synthesizer_fn is None and self.retrieval_mode == 'amem_triview' and self.amem_memory is not None:
            cutoff_epoch = _task_cutoff_epoch(task)
            cases_by_id = {c.case_id: c for c in self._eligible_cases(task, model, ledger)}
            if cutoff_epoch is None or not cases_by_id:
                return make_si_envelope(self.si_version, [], status='empty',
                                        drilldown_hint=EMPTY_NO_RETRY_HINT)
            return self.amem_memory.retrieve_and_synthesize(
                task, workbench, cases_by_id, cutoff_epoch=cutoff_epoch, query=query,
                max_findings=max_findings, quality_ledger=ledger, si_version=self.si_version,
                text_embed_fn=self.text_embed_fn)
        if synthesizer_fn is None and self.retrieval_mode == 'cast_by_case':
            eligible = self._eligible_cases(task, model, ledger)
            wiki = (self.living_wiki or self.living_wikis.get(_get(task, 'domain', 'general'))
                    or (living_wikis or {}).get(_get(task, 'domain', 'general'))
                or self.living_wikis.get('general') or (living_wikis or {}).get('general'))
            result = SixAngleCaseEngine(
                eligible, living_wiki=wiki, quality_ledger=ledger, anchor_model=model,
                embeddings=self.embeddings, feature_weights=self.feature_weights).synthesize_findings(
                    task, workbench, query=query, max_findings=max_findings, si_version=self.si_version)
            if result['status'] == 'empty':
                result['drilldown_hint'] = EMPTY_NO_RETRY_HINT
            return result
        tokens, stats = _fingerprint(task, workbench, query)
        task_domain = _get(task, 'domain', 'general')
        task_dataset = _get(task, 'dataset', '')
        scored = []
        for case in self._eligible_cases(task, model, ledger):
            if task_domain != 'general' and case.domain not in ('general', task_domain):
                continue
            ct = _tokens((case.context_tags, case.context_summary, case.domain))
            lexical = len(tokens & ct) / max(1, len(tokens | ct))
            # Dataset tokens contribute lightly without gating cross-dataset retrieval.
            dataset_tokens = _tokens(case.dataset) if case.dataset not in ('', 'unknown') else set()
            ct |= dataset_tokens
            lexical += 0.1 * len(tokens & dataset_tokens) / max(1, len(ct))
            domain_match = 1.0 if case.domain != 'general' and case.domain == task_domain else 0.0
            dataset_match = 1.0 if case.dataset not in ('', 'unknown') and case.dataset == task_dataset else 0.0
            entity = float(bool(case.entity_id) and case.entity_id == _get(task, 'entity_id', ''))
            c_scale = max(fmean(abs(x) for x in case.anchor_values if _finite(x)), 1e-6) if case.anchor_values else 1.0
            salience = fmean(abs(x) for x in case.residuals) / c_scale if case.residuals else 0
            components = dict(lexical=lexical, domain=domain_match, dataset=dataset_match, entity=entity,
                              history=_similarity(stats, case.history_stats), residual=salience / (1 + salience))
            score = sum(self.feature_weights.get(k, 0) * v for k, v in components.items())
            # With no discriminating features, retain a low-priority historical prior.
            score = max(score, 0.01)
            score *= ledger.effective_weight(case.case_id, model)
            if score > 0:
                scored.append((score, case))
        scored.sort(key=lambda pair: (-pair[0], pair[1].case_id))
        if synthesizer_fn is not None:
            result = synthesizer_fn(task, workbench, scored, query, max_findings)
            findings = result['findings'] if isinstance(result, dict) else result
            findings = findings[:max_findings]
        else:
            anchor_vals = _get(workbench, 'c0', _get(workbench, 'C0', []))
            if not isinstance(anchor_vals, (list, tuple)):
                anchor_vals = _get(anchor_vals, 'values', [])
            finite_anchor = [abs(x) for x in anchor_vals if _finite(x)]
            task_scale = max(fmean(finite_anchor), 1e-6) if finite_anchor else 1.0
            groups = {}
            for score, case in scored:
                tags = sorted(case.context_tags, key=lambda t: (-len(_tokens(t) & tokens), t))
                key = self._cluster_assignments.get(case.case_id) or case.cluster_id or (tags[0] if tags else 'general')
                groups.setdefault(key, []).append((score, case))
            horizon = _get(task, 'horizon', len(_get(task, 'axis', {}).get('forecast', [])))
            findings = []
            for key, all_rows in list(groups.items())[:max_findings]:
                rows = all_rows[:12]
                ids = [c.case_id for _, c in rows]
                events = len({c.event_group_id or c.case_id for _, c in rows})
                lows, mids, highs, agreements = [], [], [], []
                for step in range(horizon):
                    # Each event contributes once; scale-normalize residuals into target task scale.
                    per_event = {}
                    for _, c in rows:
                        if step < len(c.residuals):
                            c_vals = [abs(x) for x in c.anchor_values if _finite(x)]
                            c_scale = max(fmean(c_vals), 1e-6) if c_vals else task_scale
                            ratio = max(-5.0, min(5.0, c.residuals[step] / c_scale))
                            per_event.setdefault(c.event_group_id or c.case_id, []).append(ratio * task_scale)
                    values = [median(v) for v in per_event.values()]
                    if values:
                        mid = median(values) * len(values) / (len(values) + 3)
                        lows.append(min(_quantile(values, .1), mid))
                        mids.append(mid)
                        highs.append(max(_quantile(values, .9), mid))
                        agreements.append((abs(median(values)), max(sum(v > 0 for v in values),
                                                    sum(v < 0 for v in values), sum(v == 0 for v in values)) / len(values)))
                    else:
                        lows.append(0.0); mids.append(0.0); highs.append(0.0)
                dominant = sorted(agreements, reverse=True)[:max(1, horizon // 3)]
                agreement = fmean(v for _, v in dominant) if dominant else 0.0
                base = fmean(s / (1 + s) for s, _ in rows)
                confidence = ledger.calibrate_confidence(base, ids, anchor_model=model,
                    independent_events=events, sign_agreement=agreement)
                rel_pct = 100.0 * fmean(mids) / task_scale if mids else 0.0
                hint = dict(q10=lows, median=mids, q90=highs,
                            independent_events=events, sign_agreement=agreement)
                findings.append(_finding(ids,
                    f'{key}: {events} independent historical events show a scale-normalized anchor residual pattern (mean {rel_pct:+.1f}%, sign agreement {100*agreement:.0f}%).',
                    'Use the shrunk scale-adjusted residual profile as a conservative adjustment hypothesis; check current context and interval support before applying.',
                    confidence, hint))
        return make_si_envelope(self.si_version, findings, status='ok' if findings else 'empty',
                                drilldown_hint=('Use inspect_case_ids with source_ids to inspect eligible evidence.'
                                                if findings else EMPTY_NO_RETRY_HINT))


@dataclass
class ExperienceCard:
    card_id: str
    anchor_model: str
    aspect: str
    trigger_tags: list[str]
    source_ids: list[str]
    what_it_shows: str
    transferable_guidance: str
    quant_hint: dict | None = None
    independent_events: int = 1
    consistency_rate: float | None = None
    status: str = 'active'
    scope: str = 'universal'
    domain: str = 'general'
    dataset: str = ''

    def __post_init__(self):
        if self.scope not in ('universal', 'domain', 'dataset'):
            raise ValueError('invalid experience scope')
        if self.aspect not in ('context_effects', 'prior_profile', 'agentic'):
            raise ValueError('invalid experience aspect')


class SIExperienceStore:
    def __init__(self, anchor_model='chronos3_base', si_version='exp_v0', scope_weights: dict | None = None,
                 living_wikis=None):
        self.anchor_model = anchor_model
        self.si_version = si_version
        self._cards = {}
        self.living_wikis: dict[str, LivingWikiStore] = dict(living_wikis or {})
        self.scope_weights = dict(dataset=1.25, domain=1.10, universal=0.90)
        if scope_weights is not None:
            self.set_scope_weights(scope_weights)

    def set_living_wiki(self, wiki: LivingWikiStore):
        self.living_wikis[wiki.domain] = wiki

    def get_living_wiki(self, domain: str) -> LivingWikiStore | None:
        return self.living_wikis.get(domain)

    def set_scope_weights(self, weights):
        if not all(k in ('universal', 'domain', 'dataset') and _finite(v) and v >= 0
                   for k, v in weights.items()):
            raise ValueError('scope weights must be finite and nonnegative with valid scopes')
        self.scope_weights.update(weights)

    def export_slice(self, *, scopes=None, domains=None, datasets=None):
        store = SIExperienceStore(self.anchor_model, self.si_version,
                                  scope_weights=copy.deepcopy(self.scope_weights))
        for card in self._cards.values():
            if ((scopes is None or card.scope in scopes)
                    and (domains is None or card.domain in domains)
                    and (datasets is None or card.dataset in datasets)):
                store.add_card(copy.deepcopy(card))
        for domain, wiki in self.living_wikis.items():
            if domains is None or domain in domains:
                store.set_living_wiki(wiki.export_slice(scopes=scopes, datasets=datasets))
        return store

    def mount(self, other_store):
        if self.anchor_model != other_store.anchor_model:
            raise ValueError('anchor models must match')
        cards = copy.deepcopy(other_store._cards)
        self._cards.update(cards)
        for domain, wiki in other_store.living_wikis.items():
            if domain in self.living_wikis:
                self.living_wikis[domain].mount(wiki)
            else:
                self.living_wikis[domain] = copy.deepcopy(wiki)
        return len(cards)

    def add_card(self, card):
        card = card if isinstance(card, ExperienceCard) else ExperienceCard(**card)
        self._cards[card.card_id] = card

    def retire_card(self, card_id):
        self._cards[card_id].status = 'retired'

    def save_json(self, path):
        Path(path).write_text(json.dumps(dict(anchor_model=self.anchor_model,
            si_version=self.si_version, cards=[asdict(c) for c in self._cards.values()],
            scope_weights=self.scope_weights,
            living_wikis={domain: wiki.to_dict() for domain, wiki in self.living_wikis.items()}),
            allow_nan=False, indent=2) + '\n', encoding='utf-8')

    @classmethod
    def load_json(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        store = cls(data['anchor_model'], data['si_version'],
                    scope_weights=data.get('scope_weights'),
                    living_wikis={domain: LivingWikiStore.from_dict(wiki)
                                  for domain, wiki in data.get('living_wikis', {}).items()})
        for card in data['cards']:
            store.add_card(card)
        return store

    def query_cards(self, task, workbench, *, aspects, query=None, max_findings=3, quality_ledger=None):
        ledger = quality_ledger or QualityLedger()
        model = _get(workbench, 'anchor_model', self.anchor_model)
        tokens, stats = _fingerprint(task, workbench, query)
        features = extract_task_features(task, workbench)
        tokens = _expanded_tokens(tokens) | _expanded_tokens(list(stats))
        tokens |= _expanded_tokens(features['context_tags'])
        if features['has_unmodeled_context']:
            tokens |= {'unmodeled_event', 'unmodeled'}
        else:
            tokens.add('covariate_only')
        if any(_get(c, 'kind') in ('background', 'text') for c in (_get(task, 'contexts', []) or [])):
            tokens.add('has_background_text')
        task_domain = _get(task, 'domain', 'general')
        task_dataset = _get(task, 'dataset', '')
        ranked = []
        for card in self._cards.values():
            if card.status != 'active' or card.anchor_model not in (model, '*') or card.aspect not in aspects:
                continue
            if card.scope == 'dataset' and (not card.dataset or card.dataset != task_dataset):
                continue
            if card.scope == 'domain' and card.domain != task_domain:
                continue
            tags = _expanded_tokens(card.trigger_tags)
            if not tags or tags == {'general'}:
                score = (0.60 if not card.trigger_tags and card.scope == 'dataset'
                         and card.aspect == 'prior_profile' else 0.25)
            else:
                score = len(tokens & tags) / max(1, len(tags))
            score *= self.scope_weights.get(card.scope, 1.0)
            score *= ledger.effective_weight(card.card_id, model)
            if score <= 0:
                continue
            confidence = ledger.calibrate_confidence(min(1.0, score), [card.card_id],
                anchor_model=model, independent_events=card.independent_events,
                sign_agreement=card.consistency_rate)
            ranked.append((score, card.card_id, _finding(card.source_ids or [card.card_id],
                card.what_it_shows, card.transferable_guidance, confidence, card.quant_hint)))
        for domain in dict.fromkeys((task_domain, 'general')):
            wiki = self.living_wikis.get(domain)
            if wiki is None or wiki.anchor_model not in (model, '*'):
                continue
            if 'context_effects' in aspects or 'prior_profile' in aspects:
                generic_tags = {'unmodeled_event', 'has_background_text', 'covariate_only', 'general'}
                matched = sorted(wiki.match_blind_spots(features), key=lambda bs: (
                    -int(any(k != 'domain' for k in bs.trigger_predicates)),
                    bs.regime in generic_tags, bs.regime))
                unique = {}
                for bs in matched:
                    unique.setdefault((bs.typical_direction, bs.magnitude_note), bs)
                for bs in list(unique.values())[:1]:
                    source = f'wiki:{wiki.domain}:blindspot:{bs.regime}'
                    specific = any(k != 'domain' for k in bs.trigger_predicates)
                    bs_score = 0.95 if specific else 0.20
                    confidence = dict(level='high' if specific else 'medium',
                                      score=0.8 if specific else 0.65,
                                      basis='Matched origin-visible living-wiki blind-spot predicates.')
                    ranked.append((bs_score, source, _finding([source],
                        f'{bs.regime}: direction {bs.typical_direction}; magnitude: {bs.magnitude_note}.',
                        f'Recommended angle: {bs.recommended_angle}. Caveat: {bs.caveat}', confidence, bs.quant_hint)))
                page = wiki.domain_wiki
                if 'prior_profile' in aspects and (page.anchor_strengths or page.abstain_regimes):
                    source = f'wiki:{wiki.domain}:prior_profile'
                    ranked.append((0.20, source, _finding([source],
                        f'{wiki.domain} anchor strengths: {"; ".join(page.anchor_strengths) or "unspecified"}.',
                        f'Check whether the task matches these abstention regimes: {"; ".join(page.abstain_regimes) or "none listed"}.',
                        dict(level='medium', score=0.6, basis='Applicable domain and anchor-model profile.'))))
            if 'agentic' in aspects:
                for skill in wiki.match_skills(features, domain=task_domain, dataset=task_dataset):
                    ranked.append((1.0 + skill.priority_score, skill.skill_id, _finding([skill.skill_id],
                        f'{skill.name}: {skill.doubt_hypothesis}; opening_angle: {skill.opening_angle}.',
                        f'delivery_directive: {skill.delivery_directive}; '
                        f'followup_rules: {"; ".join(skill.followup_rules)}; stop_condition: {skill.stop_condition}.',
                        dict(level='medium', score=0.7, basis='Matched scoped living-wiki skill predicates.'))))
        ranked.sort(key=lambda row: (-row[0], row[1]))
        findings = [row[2] for row in ranked[:max_findings]]
        return make_si_envelope(self.si_version, findings, status='ok' if findings else 'empty',
                                drilldown_hint=EMPTY_NO_RETRY_HINT if not findings else None)


def _validate_args(name, args):
    validate(args, frozen_tool_schemas([name])[0]['function']['parameters'])


def make_retrieve_cases_tool(task, workbench, case_store=None, *, quality_ledger=None, synthesizer_fn=None, living_wikis=None):
    store = case_store if case_store is not None else TemporalCaseStore()
    def retrieve_cases(args):
        _validate_args('retrieve_cases', args)
        if 'inspect_case_ids' in args:
            return store.inspect_cases(task, args['inspect_case_ids'],
                anchor_model=_get(workbench, 'anchor_model', store.anchor_model), quality_ledger=quality_ledger, living_wikis=living_wikis)
        result = store.synthesize_findings(task, workbench, query=args.get('query'),
            max_findings=args.get('max_findings', 3), quality_ledger=quality_ledger, synthesizer_fn=synthesizer_fn, living_wikis=living_wikis)
        hints = _get(workbench, 'retrieved_quant_hints')
        if hints is None:
            hints = []
            if isinstance(workbench, dict):
                workbench['retrieved_quant_hints'] = hints
            else:
                workbench.retrieved_quant_hints = hints
        hints.extend(f['quant_hint'] for f in result['findings'] if 'quant_hint' in f)
        return result
    return retrieve_cases


def _experience_tool(name, aspects, task, workbench, store, ledger):
    store = store if store is not None else SIExperienceStore()
    def query_experience(args):
        _validate_args(name, args)
        selected = (args['aspect'],) if args.get('aspect', 'all') != 'all' else aspects
        return store.query_cards(task, workbench, aspects=selected, query=args.get('query'),
                                 max_findings=args.get('max_findings', 3), quality_ledger=ledger)
    query_experience.__name__ = name
    return query_experience


def make_query_reasoning_experience_tool(task, workbench, exp_store=None, *, quality_ledger=None):
    return _experience_tool('query_reasoning_experience', ('context_effects', 'prior_profile'),
                            task, workbench, exp_store, quality_ledger)


def make_query_agentic_experience_tool(task, workbench, exp_store=None, *, quality_ledger=None):
    return _experience_tool('query_agentic_experience', ('agentic',),
                            task, workbench, exp_store, quality_ledger)
