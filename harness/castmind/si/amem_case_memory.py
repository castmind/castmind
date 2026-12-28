"""Offline tri-view case memory with append-only, maturity-gated semantics.

Observable inputs and post-maturity values have separate extraction paths. Caller
supplied embeddings and origin-visible context are trusted inputs; encoders receive
only the observable text. No retrieval reads outcomes from the live task.
"""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, median, pstdev
from typing import Callable, Sequence

from castmind.context_tools import axis_epoch, extract_records
from castmind.contract import make_si_envelope, make_si_finding
from castmind.si.quality_ledger import QualityLedger
from castmind.tools.si_experience import EMPTY_NO_RETRY_HINT, CaseRecord, _finite, _stats, _quantile


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _unit(values):
    values = [float(x) if _finite(x) else 0.0 for x in values]
    scale = max(map(abs, values), default=0)
    if not scale:
        return values
    values = [x / scale for x in values]
    norm = math.sqrt(sum(x * x for x in values))
    return [x / norm for x in values]


def _cos(a, b):
    if len(a) != len(b):
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(_unit(a), _unit(b)))))


def _tokens(text):
    return re.findall(r'[\w.-]+', text.lower())


def hashed_ngram_embedding(text: str, dim: int = 128) -> list[float]:
    """Stable signed hashing, independent of Python's randomized hash seed."""
    if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
        raise ValueError('dim must be a positive integer')
    words = _tokens(text)
    features = ['w:' + w for w in words]
    features += ['b:' + a + ' ' + b for a, b in zip(words, words[1:])]
    features += ['c:' + w[i:i + 3] for w in words for i in range(len(w) - 2)]
    result = [0.0] * dim
    for feature in features:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        result[int.from_bytes(digest[:7], 'big') % dim] += 1 if digest[7] & 1 else -1
    return _unit(result)


def _embed(text, fn=None):
    result = list((fn or hashed_ngram_embedding)(text))
    if not result or not all(_finite(x) for x in result):
        raise ValueError('encoder must return a nonempty finite vector')
    return _unit(result)


def _sample(values, count):
    if not values:
        return [0.0] * count
    if count == 1:
        return [values[0]]
    out = []
    for i in range(count):
        pos = i * (len(values) - 1) / (count - 1)
        lo = int(pos)
        out.append(values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo))
    return out


def _shape(values, count):
    values = _sample(values, count)
    mean, std = fmean(values), pstdev(values)
    return [(v - mean) / max(std, 1e-12) for v in values]


def _clean_context(value):
    # Defense against outcome fields accidentally nested in otherwise visible context.
    if isinstance(value, dict):
        return {k: _clean_context(v) for k, v in value.items()
                if k not in ('actual_values', 'residuals')}
    if isinstance(value, (list, tuple)):
        return [_clean_context(v) for v in value]
    return value if not isinstance(value, float) or math.isfinite(value) else None


def _context_previews(task):
    axis = _get(task, 'axis', {})
    kind = axis.get('kind', 'index')
    history, future = axis.get('history', []), axis.get('forecast', [])
    origin = _get(task, 'origin_epoch', _get(task, 'origin_time', history[-1] if history else None))
    origin = axis_epoch(origin, kind)
    end = axis_epoch(future[-1], kind) if future else origin
    previews = []
    for item in _get(task, 'contexts', []):
        available = item.get('available_at')
        at = axis_epoch(available, kind) if available is not None else None
        if available is not None and (origin is None or at is None or at > origin):
            continue
        if item.get('visibility') == 'scenario':
            continue
        row = {k: _clean_context(item[k]) for k in ('name', 'kind', 'brief', 'summary') if k in item}
        normalized = dict(item, timestamps=item.get('timestamps'), value=item.get('value'))
        records = extract_records(normalized)
        if records:
            visible = []
            for time, value in records:
                epoch = axis_epoch(time, kind)
                known_future = item.get('visibility') == 'known_future' and at is not None
                calendar = item.get('kind') == 'calendar'
                if epoch is not None and origin is not None and (
                        epoch <= origin or ((known_future or calendar) and end is not None and epoch <= end)):
                    val_clean = _clean_context(value)
                    if isinstance(val_clean, str) and len(val_clean) > 120:
                        val_clean = val_clean[:120]
                    visible.append([time, val_clean])
            row['preview'] = visible[-6:]
        elif item.get('kind') in ('static', 'text', 'background'):
            val_clean = _clean_context(item.get('value'))
            if isinstance(val_clean, str) and len(val_clean) > 240:
                val_clean = val_clean[:240]
            row['preview'] = val_clean
        previews.append(row)
    return previews[:6]


def build_observable_key(task_or_case, workbench=None) -> dict:
    """Explicit allowlist: never accesses target actuals or residuals."""
    obj = task_or_case
    history = _get(obj, 'history_values', None)
    if history is None:
        history = _get(obj, 'history', [])
        history = _get(history, 'values', []) if isinstance(history, dict) else history
    history = [v for v in history if _finite(v)]
    anchor = _get(obj, 'anchor_values', _get(obj, 'C0', []))
    quantiles = {}
    if workbench is not None:
        anchor = _get(workbench, 'c0', _get(workbench, 'C0', anchor))
        if not isinstance(workbench, dict) and callable(getattr(workbench, 'get', None)):
            candidate = workbench.get('C0')
            quantiles = _get(candidate, 'quantiles', {}) or {}
    if not isinstance(anchor, (list, tuple)):
        quantiles = _get(anchor, 'quantiles', {}) or {}
        anchor = _get(anchor, 'values', [])
    anchor = [v for v in anchor if _finite(v)]
    q10 = _get(obj, 'anchor_q10', quantiles.get('q10', []))
    q90 = _get(obj, 'anchor_q90', quantiles.get('q90', []))
    hs, cs = _stats(history), _stats(anchor)
    scale = max(fmean(abs(v) for v in history or anchor or [1]), 1e-9)
    widths = [hi - lo for lo, hi in zip(q10, q90) if _finite(lo) and _finite(hi)]
    width = fmean(widths) / scale if widths else 0.0
    slope = hs.get('trend_slope', 0) / scale
    c_slope = cs.get('trend_slope', 0) / scale
    vol = hs.get('std', 0) / scale
    flat = hs.get('zero_diff_rate', 0)
    curvature = fmean([c - 2 * b + a for a, b, c in zip(history, history[1:], history[2:])] or [0]) / scale
    tags = sorted(set(str(t) for t in _get(obj, 'context_tags', [])))
    context = dict(known_context=_clean_context(_get(obj, 'known_context', {})),
                   context_summary=_get(obj, 'context_summary', ''), previews=_context_previews(obj))
    context_text = json.dumps(context, sort_keys=True, ensure_ascii=False)
    if len(context_text) > 480:
        context_text = context_text[:480]
    count = len(tags) + len(context['known_context']) + len(context['previews']) + bool(context['context_summary'])
    regime = 'flat' if flat >= .8 else ('rising' if slope > .001 else 'falling' if slope < -.001 else 'stable')
    fact = (f"domain={_get(obj, 'domain', 'general')} dataset={_get(obj, 'dataset', 'unknown')} "
            f"entity={_get(obj, 'entity_id', '')}; regime={regime} trend={slope:.5g} "
            f"volatility={vol:.5g} flatness={flat:.5g}; C0 slope={c_slope:.5g} width={width:.5g}; "
            f"context={context_text}; tags={','.join(tags)}")
    keywords = sorted(set(_tokens(' '.join(tags) + ' ' + context_text)))
    supplied = _get(obj, 'num_embedding', None)
    num = _unit(supplied if supplied is not None else _shape(history[-24:], 24) + _shape(anchor, 8))
    return dict(fact_text=fact, keywords=keywords, tags=tags, num_emb=num,
                feat_emb=_unit([slope, curvature, vol, flat, c_slope, width,
                                float(bool(count)), count / (count + 4), math.log1p(scale)]))


def build_mechanism_value(case: CaseRecord) -> dict:
    anchor, actual = case.anchor_values, case.actual_values
    residuals = list(case.residuals or [a - c for a, c in zip(actual, anchor)])
    if not residuals or not all(_finite(v) for v in residuals + anchor + actual):
        raise ValueError('mature cases require finite nonempty residuals')
    if (anchor and len(anchor) != len(residuals)) or (actual and len(actual) != len(residuals)):
        raise ValueError('outcome lengths differ')
    scale = max(fmean(abs(v) for v in anchor or [1]), 1e-9)
    profile = [v / scale for v in residuals]
    middle = max(1, len(profile) // 2)
    early, late, full = fmean(profile[:middle]), fmean(profile[middle:] or profile), fmean(profile)
    direction = 'underpredict' if full >= .02 else 'overpredict' if full <= -.02 else 'neutral'
    magnitude = 'small' if abs(full) < .08 else 'moderate' if abs(full) < .25 else 'large'
    stage = 'early' if abs(early) > abs(late) else 'late'
    realized = actual or [a + r for a, r in zip(anchor, residuals)]
    amp = (max(realized) - min(realized)) / max(max(anchor) - min(anchor), .01 * scale) if realized and anchor else 1.0
    coverage = [lo <= y <= hi for y, lo, hi in zip(realized, case.anchor_q10, case.anchor_q90)]
    return dict(early_bias_rel=early, late_bias_rel=late, full_bias_rel=full,
                direction=direction, magnitude_bucket=magnitude,
                peak_step_ratio=max(range(len(profile)), key=lambda i: abs(profile[i])) / max(1, len(profile) - 1),
                realized_vs_c0_amp_ratio=amp, c0_step_cov80=fmean(coverage) if coverage else None,
                residual_profile_rel=profile,
                mechanism_signature=f'{case.domain}:{direction}:{stage}:{magnitude}',
                mechanism_explanation=f'{direction}: {stage} residual dominates; relative early/late bias {early:.3f}/{late:.3f}, full {full:.3f} ({magnitude}).')


@dataclass
class SemanticSnapshot:
    valid_from_epoch: float
    evolved_keywords: list[str]
    evolved_tags: list[str]
    sem_emb: list[float]
    note: str = ''


@dataclass(frozen=True)
class CaseNote:
    case_id: str
    anchor_model: str
    domain: str
    dataset: str
    entity_id: str
    event_group_id: str
    origin_epoch: float
    target_end_epoch: float
    observable_fact_text: str
    base_keywords: list[str]
    base_tags: list[str]
    num_emb: list[float]
    feat_emb: list[float]
    base_sem_emb: list[float]
    mechanism_value: dict
    snapshots: list[SemanticSnapshot] = field(default_factory=list)

    def __post_init__(self):
        self.snapshots.sort(key=lambda s: s.valid_from_epoch)

    def active_semantic_state(self, cutoff_epoch: float):
        active = [s for s in self.snapshots if self.target_end_epoch <= s.valid_from_epoch <= cutoff_epoch]
        if active:
            s = max(active, key=lambda s: s.valid_from_epoch)
            return list(s.evolved_keywords), list(s.evolved_tags), list(s.sem_emb)
        return list(self.base_keywords), list(self.base_tags), list(self.base_sem_emb)


@dataclass
class CausalCaseLink:
    src_id: str
    dst_id: str
    edge_type: str
    valid_from_epoch: float
    strength: float
    note: str = ''


def _semantic_text(fact, keywords, tags):
    return fact + ' ' + ' '.join(keywords) + ' ' + ' '.join(tags)


def _event(note):
    return (note.dataset, note.entity_id, note.event_group_id or str(note.origin_epoch)) if not note.event_group_id else ('event', note.event_group_id)


class TriViewCaseMemory:
    def __init__(self, anchor_model='chronos3_base', *, branch_weights=None,
                 text_embed_fn: Callable[[str], Sequence[float]] | None = None):
        self.anchor_model = anchor_model
        self.notes: dict[str, CaseNote] = {}
        self.links: list[CausalCaseLink] = []
        self.branch_weights = dict(branch_weights or {'num': .35, 'feat': .30, 'sem': .35})
        if set(self.branch_weights) != {'num', 'feat', 'sem'} or not all(
                _finite(v) and v >= 0 for v in self.branch_weights.values()) or not math.isclose(sum(self.branch_weights.values()), 1):
            raise ValueError('branch weights must be nonnegative and sum to one')
        self.evolution_log: list[dict] = []
        self.text_embed_fn = text_embed_fn

    def _similarity(self, a, b, cutoff=None):
        sem = b.base_sem_emb if cutoff is None else b.active_semantic_state(cutoff)[2]
        return sum(self.branch_weights[k] * _cos(x, y) for k, x, y in (
            ('num', a['num_emb'], b.num_emb), ('feat', a['feat_emb'], b.feat_emb), ('sem', a['sem_emb'], sem)))

    def _add_link(self, a, b, kind, epoch, strength):
        if not any({l.src_id, l.dst_id} == {a.case_id, b.case_id} and l.edge_type == kind for l in self.links):
            self.links.append(CausalCaseLink(a.case_id, b.case_id, kind,
                                             max(epoch, a.target_end_epoch, b.target_end_epoch), strength))

    def ingest_case(self, case: CaseRecord, *, origin_epoch: float, target_end_epoch: float,
                    num_emb=None, text_embed_fn=None, link_new_case=True) -> CaseNote:
        if not all(_finite(x) for x in (origin_epoch, target_end_epoch)) or target_end_epoch < origin_epoch:
            raise ValueError('invalid maturity interval')
        if case.case_id in self.notes:
            raise ValueError('case IDs are immutable; duplicate ID')
        key = build_observable_key(case)
        if num_emb is not None:
            key['num_emb'] = _unit(num_emb)
        sem = _embed(_semantic_text(key['fact_text'], key['keywords'], key['tags']), text_embed_fn or self.text_embed_fn)
        note = CaseNote(case.case_id, case.anchor_model, case.domain, case.dataset, case.entity_id,
                        case.event_group_id, origin_epoch, target_end_epoch, key['fact_text'], key['keywords'],
                        key['tags'], key['num_emb'], key['feat_emb'], sem, build_mechanism_value(case))
        if link_new_case:
            candidates = {'same_mechanism': [], 'contrast_counterexample': []}
            for peer in self.notes.values():
                if peer.domain != note.domain or peer.anchor_model != note.anchor_model or _event(peer) == _event(note):
                    continue
                a, b = note.mechanism_value, peer.mechanism_value
                res_cos = _cos(_sample(a['residual_profile_rel'], 24), _sample(b['residual_profile_rel'], 24))
                sim = self._similarity(dict(key, sem_emb=sem), peer)
                if res_cos >= .72 and a['direction'] == b['direction'] != 'neutral' and (
                        _cos(note.num_emb, peer.num_emb) < .75 or (note.dataset, note.entity_id) != (peer.dataset, peer.entity_id)):
                    candidates['same_mechanism'].append((res_cos, peer))
                if sim >= .65 and res_cos <= -.35 and a['full_bias_rel'] * b['full_bias_rel'] < 0 and min(abs(a['full_bias_rel']), abs(b['full_bias_rel'])) >= .08:
                    candidates['contrast_counterexample'].append((sim, peer))
            for kind, limit in (('same_mechanism', 3), ('contrast_counterexample', 2)):
                for strength, peer in sorted(candidates[kind], key=lambda p: (-p[0], p[1].case_id))[:limit]:
                    self._add_link(note, peer, kind, target_end_epoch, strength)
        self.notes[note.case_id] = note
        return note

    def evolve_from_matured_batch(self, matured_case_ids: Sequence[str], batch_mature_epoch: float,
                                 *, text_embed_fn=None, llm_tagger_fn=None, min_cluster_events=3) -> dict:
        if not _finite(batch_mature_epoch) or min_cluster_events < 1:
            raise ValueError('invalid batch maturity or minimum support')
        selected = [self.notes[cid] for cid in dict.fromkeys(matured_case_ids)]
        if any(n.target_end_epoch > batch_mature_epoch for n in selected):
            raise ValueError('batch contains an immature case')
        if any(s.valid_from_epoch > batch_mature_epoch for n in selected for s in n.snapshots):
            raise ValueError('cannot backdate evolution')
        groups = {}
        for n in selected:
            if n.mechanism_value['direction'] != 'neutral':
                groups.setdefault((n.anchor_model, n.mechanism_value['mechanism_signature']), []).append(n)
        updates = []
        for (_, signature), nodes in sorted(groups.items()):
            if len({_event(n) for n in nodes}) < min_cluster_events:
                continue
            shared = set.intersection(*(set(n.base_keywords) for n in nodes))
            if llm_tagger_fn:
                # The tagger sees observable evidence only; it cannot embed outcome labels.
                proposed = llm_tagger_fn([dict(fact_text=n.observable_fact_text, keywords=n.base_keywords,
                                               tags=n.base_tags) for n in nodes])
                if isinstance(proposed, dict):
                    proposed = proposed.get('keywords', []) + proposed.get('tags', [])
                shared = {str(t) for t in proposed if set(_tokens(str(t))) <= shared}
            terms = sorted(shared, key=lambda t: (-len(t), t))[:3]
            pending = []
            for n in nodes:
                if any(s.valid_from_epoch == batch_mature_epoch for s in n.snapshots):
                    continue
                keywords = sorted(set(n.base_keywords + terms))
                tags = sorted(set(n.base_tags + terms))
                sem = _embed(_semantic_text(n.observable_fact_text, keywords, tags), text_embed_fn or self.text_embed_fn)
                pending.append((n, SemanticSnapshot(batch_mature_epoch, keywords, tags, sem, 'Shared observable cluster terms')))
            for n, snapshot in pending:
                n.snapshots.append(snapshot)
                updates.append(n.case_id)
            for i, a in enumerate(nodes):
                for b in nodes[i + 1:]:
                    if _event(a) != _event(b):
                        strength = _cos(_sample(a.mechanism_value['residual_profile_rel'], 24), _sample(b.mechanism_value['residual_profile_rel'], 24))
                        self._add_link(a, b, 'same_mechanism', batch_mature_epoch, max(0, strength))
        record = dict(valid_from_epoch=batch_mature_epoch, updated_case_ids=updates)
        self.evolution_log.append(record)
        return record

    def retrieve_and_synthesize(self, task, workbench, cases_by_id: dict[str, CaseRecord], *,
                               cutoff_epoch: float, query: str | None = None, max_findings=3,
                               quality_ledger: QualityLedger | None = None, si_version='exp_v0', text_embed_fn=None) -> dict:
        if not _finite(cutoff_epoch):
            raise ValueError('cutoff must be finite')
        # An explicit task origin also bounds the caller's cutoff.
        axis = _get(task, 'axis', {})
        origin = _get(task, 'origin_epoch', _get(task, 'origin_time', (axis.get('history') or [None])[-1]))
        if origin is not None:
            parsed = axis_epoch(origin, axis.get('kind', 'index'))
            if parsed is None or not _finite(parsed):
                return make_si_envelope(si_version, [], status='empty', drilldown_hint=EMPTY_NO_RETRY_HINT)
            cutoff_epoch = min(cutoff_epoch, parsed)
        ledger = quality_ledger or QualityLedger()
        model = _get(workbench, 'anchor_model', self.anchor_model)
        eligible = {cid: n for cid, n in self.notes.items() if n.anchor_model == model
                    and n.target_end_epoch <= cutoff_epoch and n.domain == _get(task, 'domain', 'general')
                    and (not cases_by_id or cid in cases_by_id)
                    and not ledger.is_retired(cid, model)}
        empty = lambda: make_si_envelope(si_version, [], status='empty', drilldown_hint=EMPTY_NO_RETRY_HINT)
        if not eligible or max_findings <= 0:
            return empty()
        key = build_observable_key(task, workbench)
        key['sem_emb'] = _embed(_semantic_text(key['fact_text'], key['keywords'], key['tags']) + (' ' + query if query else ''), text_embed_fn or self.text_embed_fn)
        sims = {cid: self._similarity(key, n, cutoff_epoch) for cid, n in eligible.items()}
        if _get(task, 'dataset', 'unknown') not in {n.dataset for n in eligible.values()} and max(sims.values()) < .58:
            return empty()
        scores = {cid: sims[cid] * ledger.effective_weight(cid, model) for cid in eligible}
        ordered = sorted(eligible, key=lambda cid: (-scores[cid], cid))
        anchors, events = [], set()
        for cid in ordered:
            event = _event(eligible[cid])
            if event not in events:
                anchors.append(cid)
                events.add(event)
            if len(anchors) == 6:
                break
        causal = [l for l in self.links if l.valid_from_epoch <= cutoff_epoch and l.src_id in eligible and l.dst_id in eligible
                  and l.valid_from_epoch >= max(eligible[l.src_id].target_end_epoch, eligible[l.dst_id].target_end_epoch)]
        peers = []
        for l in sorted(causal, key=lambda l: -l.strength):
            if l.edge_type == 'same_mechanism' and (l.src_id in anchors or l.dst_id in anchors):
                cid = l.dst_id if l.src_id in anchors else l.src_id
                if cid not in anchors + peers and _event(eligible[cid]) not in events:
                    peers.append(cid)
                    events.add(_event(eligible[cid]))
                if len(peers) == 2:
                    break
        contrasts = [l for l in causal if l.edge_type == 'contrast_counterexample'
                     and (l.src_id in anchors + peers or l.dst_id in anchors + peers)]
        contrast = max(contrasts, key=lambda l: l.strength, default=None)
        ids = anchors + peers
        values = [eligible[cid].mechanism_value for cid in ids]
        n = len(ids)
        biases = [v['full_bias_rel'] for v in values]
        agreement = max(sum(v >= .02 for v in biases), sum(v <= -.02 for v in biases)) / n
        horizon = len(_get(workbench, 'c0', _get(task, 'anchor_values', []))) or len(values[0]['residual_profile_rel'])
        profiles = [_sample(v['residual_profile_rel'], horizon) for v in values]
        shrink = .5 * n / (n + 4)
        summary = {name: [shrink * _quantile(list(step), q) for step in zip(*profiles)]
                   for name, q in (('median', .5), ('q10', .1), ('q90', .9))}
        amp = median(v['realized_vs_c0_amp_ratio'] for v in values)
        coverage = [v['c0_step_cov80'] for v in values if v['c0_step_cov80'] is not None]
        stats = dict(independent_events=n, sign_agreement=agreement, realized_vs_c0_amp_ratio=amp,
                     empirical_step_cov80=fmean(coverage) if coverage else None,
                     early_bias_rel=median(v['early_bias_rel'] for v in values),
                     late_bias_rel=median(v['late_bias_rel'] for v in values), shrunk_residual_profile=summary,
                     residual_units='relative_to_mean_absolute_C0')
        top_sim = max(sims[cid] for cid in anchors)
        hint = None
        if n >= 3 and agreement >= .72 and top_sim >= .52 and not (contrast and contrast.strength >= .75):
            hint = dict(summary, independent_events=n, sign_agreement=agreement, amp_ratio=amp,
                        units='relative_to_mean_absolute_C0')
        confidence = ledger.calibrate_confidence(max(0, min(1, top_sim)), ids, anchor_model=model,
                                                independent_events=n, sign_agreement=agreement)
        evidence = '\n'.join(
            f'{cid}: {eligible[cid].observable_fact_text[:280]} => {eligible[cid].mechanism_value["mechanism_explanation"]}'
            for cid in ids[:4]
        )
        compact_stats = {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in stats.items()
            if k != 'shrunk_residual_profile'
        }
        compact_stats['shrunk_median_preview'] = [round(x, 4) for x in summary['median'][:12]]
        shows = 'Pillar 1 — Case and mechanism evidence:\n' + evidence + '\nCross-shape peers: ' + ', '.join(peers[:4])
        shows += '\nPillar 2 — Statistical and volatility support: ' + json.dumps(compact_stats, sort_keys=True)
        findings = [make_si_finding(ids, shows, 'Check observable context compatibility; relative residual profiles require the live C0 scale before use.',
                                    confidence['level'], confidence['score'], confidence['basis'], hint)]
        if contrast and max_findings >= 2:
            findings.append(make_si_finding([contrast.src_id, contrast.dst_id],
                            'Contrast counterexample: an observable twin had the opposite residual outcome.',
                            'Do not transfer a directional correction without resolving the contextual difference.',
                            'low', min(.39, max(0, contrast.strength)), 'Causal opposite-outcome evidence; no quantitative correction.'))
        return make_si_envelope(si_version, findings[:max_findings], extra=dict(
            anchor_ids=anchors, peer_ids=peers, scores=scores, statistics=stats))

    def to_dict(self):
        return dict(anchor_model=self.anchor_model, branch_weights=dict(self.branch_weights),
                    notes={cid: asdict(n) for cid, n in self.notes.items()},
                    links=[asdict(l) for l in self.links], evolution_log=json.loads(json.dumps(self.evolution_log)))

    @classmethod
    def from_dict(cls, data):
        memory = cls(data['anchor_model'], branch_weights=data['branch_weights'])
        for cid, raw in data['notes'].items():
            raw = dict(raw)
            raw['snapshots'] = [SemanticSnapshot(**s) for s in raw.get('snapshots', [])]
            memory.notes[cid] = CaseNote(**raw)
        memory.links = [CausalCaseLink(**l) for l in data['links']]
        memory.evolution_log = json.loads(json.dumps(data.get('evolution_log', [])))
        return memory

    def save_json(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + '\n', encoding='utf-8')

    @classmethod
    def load_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
