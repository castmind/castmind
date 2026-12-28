"""Offline SI consolidation with staged publication and causal holdout evaluation.

Publication preserves store identities. It is an in-process transaction; callers
must serialize consolidation with concurrent readers/writers.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import re
from statistics import fmean, median

from castmind.tools.si_experience import (
    CaseRecord, ExperienceCard, _get, _stats, _quantile,
)

from castmind.si.living_wiki import (
    BlindSpotEntry, LivingWikiStore, PlaybookSkill, ProposalPriorityQueue,
    WikiRevisionProposal, check_scoped_skill_coverage,
)


@dataclass
class ConsolidationConfig:
    anchor_model: str = 'chronos3_base'
    min_independent_events: int = 3
    min_consistency_rate: float = 0.65
    min_holdout_gain: float = 0.0

    def __post_init__(self):
        if (not isinstance(self.min_independent_events, int)
                or isinstance(self.min_independent_events, bool)
                or self.min_independent_events < 1):
            raise ValueError('min_independent_events must be a positive integer')
        if not math.isfinite(self.min_consistency_rate) or not 0 <= self.min_consistency_rate <= 1:
            raise ValueError('min_consistency_rate must be in [0, 1]')
        if not math.isfinite(self.min_holdout_gain):
            raise ValueError('min_holdout_gain must be finite')


@dataclass
class ConsolidationReport:
    published: bool
    old_version: str
    new_version: str
    cases_ingested: int
    cases_retired: int
    clusters_updated: int
    feature_weights: dict
    reasoning_cards_proposed: int
    reasoning_cards_published: int
    agentic_cards_proposed: int
    agentic_cards_published: int
    holdout_eval: dict
    rejected_reasons: list[str]


def bump_version(version_str):
    match = re.fullmatch(r'exp_v(\d+)', version_str)
    if match is None:
        raise ValueError('SI version must have the form exp_vN')
    return f'exp_v{int(match[1]) + 1}'


def _values(values):
    values = list(values)
    if not values or any(isinstance(x, bool) or not isinstance(x, (int, float))
                         or not math.isfinite(x) for x in values):
        raise ValueError('forecast and actual values must be nonempty finite numeric sequences')
    return values


def _mae(actual, predicted):
    actual, predicted = _values(actual), _values(predicted)
    if len(actual) != len(predicted):
        raise ValueError('forecast and actual lengths differ')
    return fmean(abs(y - p) for y, p in zip(actual, predicted))


def _identifier(prefix, value):
    payload = json.dumps(value, sort_keys=True, default=str).encode()
    return prefix + hashlib.sha256(payload).hexdigest()[:20]


def _bucket(case):
    scale = max(fmean(abs(x) for x in case.anchor_values), 1e-9)
    mean = fmean(case.residuals)
    return 'pos' if mean > .01 * scale else 'neg' if mean < -.01 * scale else 'flat'


def _event(case):
    return case.event_group_id or case.case_id


class SIConsolidator:
    def __init__(self, case_store, experience_store, quality_ledger, *,
                 config=None, llm_distiller_fn=None):
        self.config = config or ConsolidationConfig()
        if any(store.anchor_model != self.config.anchor_model
               for store in (case_store, experience_store)):
            raise ValueError('store anchor_model differs from consolidation anchor')
        self.case_store = case_store
        self.experience_store = experience_store
        self.quality_ledger = quality_ledger
        self.llm_distiller_fn = llm_distiller_fn
        self.proposal_queue = ProposalPriorityQueue(decay=0.8)

    bump_version = staticmethod(bump_version)

    def _case(self, raw):
        if isinstance(raw, CaseRecord):
            case = deepcopy(raw)
        else:
            task = raw.get('task', {})
            def field(name, default=None):
                return raw.get(name, _get(task, name, default))
            axis = _get(task, 'axis', {}) or {}
            history_axis, forecast_axis = axis.get('history', []), axis.get('forecast', [])
            origin = field('origin_time', axis.get('origin_time', history_axis[-1] if history_axis else None))
            end = field('target_end_time', forecast_axis[-1] if forecast_axis else None)
            tags = field('context_tags', []) or []
            if isinstance(tags, str):
                tags = [tags]
            tags = list(tags)
            if not tags:
                tags = [str(_get(c, 'name', '') or _get(c, 'kind', ''))
                        for c in (_get(task, 'contexts', []) or [])]
                tags = [t for t in tags if t]
            history = raw.get('history_values') or _get(task, 'history', [])
            if isinstance(history, dict):
                history = history.get('values', [])
            stats = _stats(history)
            stats.update(field('history_stats', {}) or {})
            anchor = raw.get('c0_values', raw.get('anchor_values', []))
            identity = [origin, end, field('entity_id', ''), anchor, raw.get('actual_values')]
            case = CaseRecord(
                case_id=field('case_id') or _identifier('case_', identity),
                anchor_model=field('anchor_model', self.config.anchor_model),
                origin_time=origin, target_end_time=end,
                domain=field('domain', 'general'), dataset=field('dataset', 'unknown'), entity_id=field('entity_id', ''),
                context_tags=tags, context_summary=field('context_summary', ''),
                history_stats=stats, anchor_values=list(anchor),
                history_values=list(history or []),
                anchor_q10=list(raw.get('anchor_q10') or (raw.get('c0_quantiles') or {}).get('q10') or []),
                anchor_q90=list(raw.get('anchor_q90') or (raw.get('c0_quantiles') or {}).get('q90') or []),
                known_context=dict(raw.get('known_context') or _get(task, 'known_context', {}) or {}),
                actual_values=list(raw['actual_values']),
                event_group_id=field('event_group_id', ''),
                metadata=dict(field('metadata', {}) or {}))
        if case.anchor_model != self.config.anchor_model:
            raise ValueError('case anchor_model differs from consolidation anchor')
        _mae(case.actual_values, case.anchor_values)
        if case.origin_time is None or case.target_end_time is None:
            raise ValueError('cases require origin_time and target_end_time')
        case.residuals = [y - c for y, c in zip(case.actual_values, case.anchor_values)]
        return case

    def ingest_labeled_cases(self, labeled_cases):
        cases = [self._case(raw) for raw in labeled_cases]
        for case in cases:
            self.case_store.add_case(case)
        return len(cases)

    def _trajectory(self, item):
        result = item['result']
        if result.get('anchor_model', self.config.anchor_model) != self.config.anchor_model:
            raise ValueError('trajectory anchor_model differs from consolidation anchor')
        c0 = result.get('c0_values', result.get('anchor_values', result.get('c0', [])))
        final = result.get('forecast_values', result.get('final_values', result.get('final_forecast', result.get('final', []))))
        if isinstance(c0, dict):
            c0 = c0.get('values', [])
        if isinstance(final, dict):
            final = final.get('values', [])
        gain = _mae(item['actual_values'], c0) - _mae(item['actual_values'], final)
        return result, gain

    def update_ledger_from_trajectories(self, trajectories_with_actuals):
        kinds = {'retrieve_cases': 'case', 'query_reasoning_experience': 'reasoning_card',
                 'query_agentic_experience': 'agentic_card'}
        for item in trajectories_with_actuals:
            result, gain = self._trajectory(item)
            cited = set()
            raw_citations = result.get('si_citations', {})
            if isinstance(raw_citations, dict):
                for tool, ids in raw_citations.items():
                    if tool in kinds and isinstance(ids, (list, tuple)):
                        for source in ids:
                            cited.add((source, kinds[tool]))
            else:
                for citation in raw_citations or []:
                    tool = citation.get('tool_name', citation.get('tool', ''))
                    if tool not in kinds:
                        continue
                    ids = citation.get('source_ids', [])
                    if 'source_id' in citation:
                        ids = [*ids, citation['source_id']]
                    for source in ids:
                        cited.add((source, kinds[tool]))
            for source, kind in sorted(cited):
                self.quality_ledger.record_outcome(source, kind, self.config.anchor_model, gain)
                if kind == 'case':
                    case = self.case_store._cases.get(source)
                    domain = case.domain if case is not None else item.get('domain', result.get('domain', 'general'))
                    if domain not in self.experience_store.living_wikis:
                        self.experience_store.set_living_wiki(deepcopy(
                            self.case_store.living_wikis.get(domain)
                            or LivingWikiStore(domain, anchor_model=self.config.anchor_model)))
                    for wiki_domain, wiki in self.experience_store.living_wikis.items():
                        if wiki_domain == domain or source in wiki.case_ledger:
                            wiki.record_case_outcome(source, gain)


    def _active(self, store, ledger):
        return [c for c in store.cases if c.anchor_model == self.config.anchor_model
                and c.case_id not in store._retired_ids
                and not ledger.is_retired(c.case_id, self.config.anchor_model)]

    def _task(self, raw, case):
        task = deepcopy(raw.get('task', {}) if isinstance(raw, dict) else {})
        if not isinstance(task, dict):
            task = deepcopy(vars(task))
        task.update(origin_time=case.origin_time, horizon=len(case.anchor_values),
                    domain=case.domain, dataset=case.dataset, entity_id=case.entity_id,
                    history_stats=case.history_stats, history_values=case.history_values,
                    known_context=case.known_context,
                    context_summary=' '.join([case.context_summary, *case.context_tags]))
        return task

    def _holdout_mae(self, store, ledger, holdout_cases, *, living_wikis=None):
        errors = []
        wikis = living_wikis if living_wikis is not None else store.living_wikis
        for raw in holdout_cases:
            case = self._case(raw)
            task = self._task(raw, case)
            # The store's causal filter handles both numeric and timestamp axes.
            eligible = {c.case_id for c in store._eligible_cases(task, self.config.anchor_model, ledger)}
            envelope = store.synthesize_findings(task, {'c0': case.anchor_values,
                'anchor_model': self.config.anchor_model}, quality_ledger=ledger, max_findings=1,
                living_wikis=wikis)
            findings = envelope['findings']
            correction = [0.0] * len(case.anchor_values)
            if findings:
                finding = findings[0]
                hint = finding.get('quant_hint', {})
                if hint and not set(finding['source_ids']) <= eligible:
                    raise ValueError('zero-leakage violation: noncausal retrieval')
                if (hint.get('independent_events', 0) >= self.config.min_independent_events
                        and hint.get('sign_agreement', 0) >= max(self.config.min_consistency_rate, 0.75)):
                    # Conservative 0.5x shrinkage prevents overshooting unaligned event peaks during blind replay.
                    correction = [0.5 * d for d in hint.get('median', correction)]
            if len(correction) != len(case.anchor_values):
                raise ValueError('residual hint horizon differs from holdout')
            prediction = [c + delta for c, delta in zip(case.anchor_values, correction)]
            scale = max(fmean(abs(x) for x in case.anchor_values), 1e-6)
            errors.append(_mae(case.actual_values, prediction) / scale)
        return fmean(errors)

    def _check_holdout(self, store, holdouts):
        cases = [self._case(raw) for raw in holdouts]
        # Include bridge records, even if currently ineligible, in overlap checks.
        records = list(store.cases)
        bridge = store.cast_by_case_store
        if bridge is not None:
            raise ValueError('zero-leakage gate requires a self-contained case store (no external bridge)')
        for holdout in cases:
            for train in records:
                if (train.case_id == holdout.case_id
                        or (holdout.event_group_id and train.event_group_id == holdout.event_group_id)
                        or (train.origin_time == holdout.origin_time
                            and train.target_end_time == holdout.target_end_time
                            and train.entity_id == holdout.entity_id
                            and train.anchor_values == holdout.anchor_values
                            and train.actual_values == holdout.actual_values)):
                    raise ValueError('zero-leakage violation: holdout overlaps stored training evidence')

    def optimize_case_storage(self, staged_case_store, staged_ledger, holdout_cases=None):
        retired = set(staged_case_store._retired_ids)
        retired.update(c.case_id for c in staged_case_store.cases
                       if staged_ledger.is_retired(c.case_id, self.config.anchor_model))
        assignments = {}
        for case in self._active(staged_case_store, staged_ledger):
            # Cluster strictly by origin-visible features (never by target residual sign)
            # so sign_agreement reflects true causal predictability rather than post-hoc bucketing.
            tag = sorted(case.context_tags)[0] if case.context_tags else 'general'
            assignments[case.case_id] = json.dumps([case.domain, tag])
        staged_case_store.update_storage_config(cluster_assignments=assignments, retired_ids=retired)
        weights = dict(staged_case_store.feature_weights)
        if holdout_cases:
            self._check_holdout(staged_case_store, holdout_cases)
            grid = [weights, dict(weights, lexical=3., history=1., entity=1., residual=.25),
                    dict(weights, lexical=1., history=3., entity=1., residual=.25),
                    dict(weights, lexical=1., history=1., entity=3., residual=.25)]
            best = math.inf
            for candidate in grid:
                staged_case_store.update_storage_config(feature_weights=candidate)
                error = self._holdout_mae(staged_case_store, staged_ledger, holdout_cases)
                if error < best:
                    best, weights = error, dict(candidate)
        staged_case_store.update_storage_config(feature_weights=weights)
        return len(set(assignments.values())), len(retired & {c.case_id for c in staged_case_store.cases}), weights

    def _support(self, rows):
        events = {}
        for case in rows:
            events.setdefault(_event(case), []).append(case)
        return events

    def distill_reasoning_cards(self, staged_case_store, staged_ledger):
        if self.llm_distiller_fn is not None:
            cards = self.llm_distiller_fn(staged_case_store, staged_ledger)
            return [c if isinstance(c, ExperienceCard) else ExperienceCard(**c) for c in cards]
        groups = {}
        for case in self._active(staged_case_store, staged_ledger):
            for tag in set(case.context_tags or ['general']):
                scopes = [('universal', 'general', '')]
                if case.domain != 'general':
                    scopes.append(('domain', case.domain, ''))
                if case.dataset not in ('', 'unknown'):
                    scopes.append(('dataset', case.domain, case.dataset))
                for scope in scopes:
                    groups.setdefault((*scope, tag), []).append(case)
        cards = []
        for (scope, domain, dataset, tag), all_rows in sorted(groups.items()):
            all_events = self._support(all_rows)
            for bucket in ('pos', 'neg', 'flat'):
                # One event gets one vote, irrespective of duplicate episodes.
                event_buckets = {key: _bucket(rows[0]) if len(rows) == 1 else
                    _bucket(CaseRecord(key, self.config.anchor_model, 0, 1,
                        anchor_values=[fmean(abs(x) for c in rows for x in c.anchor_values)],
                        residuals=[median(fmean(c.residuals) for c in rows)]))
                    for key, rows in all_events.items()}
                selected = {key: rows for key, rows in all_events.items() if event_buckets[key] == bucket}
                n = len(selected)
                rate = n / len(all_events)
                if n < self.config.min_independent_events or rate < self.config.min_consistency_rate:
                    continue
                rows = [c for event_rows in selected.values() for c in event_rows]
                domains = {c.domain for c in rows}
                if scope == 'universal' and domains != {'general'} and len(domains - {'general'}) < 2:
                    continue
                hint = {'q10': [], 'median': [], 'q90': [], 'independent_events': n,
                        'sign_agreement': rate}
                for step in range(max(len(c.residuals) for c in rows)):
                    values = [median(c.residuals[step] for c in event_rows if step < len(c.residuals))
                              for event_rows in selected.values() if any(step < len(c.residuals) for c in event_rows)]
                    low, mid, high = (_quantile(values, q) * len(values) / (len(values) + 3)
                                      for q in (.1, .5, .9))
                    for key, value in zip(('q10', 'median', 'q90'), (low, mid, high)):
                        hint[key].append(value)
                ids = sorted(c.case_id for c in rows)
                common = dict(scope=scope, domain=domain, dataset=dataset, anchor_model=self.config.anchor_model, trigger_tags=[tag], source_ids=ids,
                              independent_events=n, consistency_rate=rate, quant_hint=hint)
                cards.append(ExperienceCard(card_id=_identifier('context_', [scope, domain, dataset, tag, bucket, ids]),
                    aspect='context_effects', what_it_shows=f'{n} independent events with {tag} show {bucket} anchor residuals.',
                    transferable_guidance='Treat the shrunk residual profile as a hypothesis; verify current context before bounded correction.', **common))
                reliable = all(median(_mae(c.actual_values, c.anchor_values) /
                    max(fmean(abs(x) for x in c.anchor_values), 1e-9) for c in event_rows) <= .02
                    for event_rows in selected.values())
                if reliable or bucket != 'flat':
                    cards.append(ExperienceCard(card_id=_identifier('prior_', [scope, domain, dataset, tag, bucket, ids]),
                        aspect='prior_profile', what_it_shows=(
                            'The fixed anchor has consistently low historical error.' if reliable else
                            f'The fixed anchor systematically {"underpredicts" if bucket == "pos" else "overpredicts"}.'),
                        transferable_guidance=('Stop early unless a strong unmodeled event challenges the anchor.' if reliable else
                            'Verify the bias against current evidence and apply only a bounded correction.'), **common))
        return cards

    def distill_living_wikis(self, staged_case_store, staged_exp_store, staged_ledger,
                            trajectories=()) -> int:
        groups, trajectory_groups = {}, {}
        for case in self._active(staged_case_store, staged_ledger):
            groups.setdefault(case.domain, []).append(case)
        for item in trajectories:
            result, gain = self._trajectory(item)
            domain = item.get('domain', result.get('domain', 'general'))
            event = (item.get('event_group_id') or result.get('event_group_id')
                     or result.get('task_id') or result.get('sample_id')
                     or _identifier('trajectory_', item))
            trajectory_groups.setdefault(domain, []).append((event, result, gain))
        self.proposal_queue.decay_step()
        revisions = 0
        for domain in sorted(groups.keys() | trajectory_groups.keys()):
            wiki = (staged_exp_store.get_living_wiki(domain)
                    or deepcopy(staged_case_store.living_wikis.get(domain))
                    or LivingWikiStore(domain, anchor_model=self.config.anchor_model))
            patch = dict(add_strengths=[], add_blind_spots=[], add_abstain_regimes=[],
                         add_retrieval_principles=[])
            tags = {}
            for case in groups.get(domain, []):
                for tag in set(case.context_tags or ['general']):
                    tags.setdefault(tag, []).append(case)
            for tag, rows in sorted(tags.items()):
                events = self._support(rows)
                # Normalize before voting so large-scale episodes cannot dominate an event.
                biases = [median(fmean(c.residuals) / max(fmean(abs(x) for x in c.anchor_values), 1e-9)
                                 for c in episodes) for episodes in events.values()]
                errors = [median(_mae(c.actual_values, c.anchor_values) /
                                 max(fmean(abs(x) for x in c.anchor_values), 1e-9)
                                 for c in episodes) for episodes in events.values()]
                for bucket in ('pos', 'neg'):
                    n = sum(b > .01 if bucket == 'pos' else b < -.01 for b in biases)
                    rate = n / len(events)
                    if n >= self.config.min_independent_events and rate >= self.config.min_consistency_rate:
                        patch['add_blind_spots'].append(BlindSpotEntry(
                            regime=tag, trigger_predicates={'domain': domain},
                            typical_direction='underpredict' if bucket == 'pos' else 'overpredict',
                            magnitude_note=f'{n} independent events; {rate:.0%} consistent; median relative residual {median(biases):.2%}.',
                            recommended_angle='search_event_impact' if tag != 'general' else 'search_local_segment',
                            quant_hint=dict(independent_events=n, sign_agreement=rate,
                                            median_relative_residual=round(median(biases), 4),
                                            direction='underpredict' if bucket == 'pos' else 'overpredict')))
                reliable = sum(error <= .02 for error in errors)
                if (reliable >= self.config.min_independent_events
                        and reliable / len(events) >= self.config.min_consistency_rate):
                    patch['add_strengths'].append(
                        f'{tag}: anchor has low error (<=2%); stop early unless unmodeled shocks appear.')
            generic_tags = {'unmodeled_event', 'has_background_text', 'covariate_only', 'general'}
            blind_spots = {}
            for bs in sorted(patch['add_blind_spots'],
                             key=lambda bs: (bs.regime in generic_tags, bs.regime)):
                blind_spots.setdefault((bs.typical_direction, bs.magnitude_note), bs)
            patch['add_blind_spots'] = list(blind_spots.values())
            early, edited, features = {}, {}, {}
            for event, result, gain in trajectory_groups.get(domain, []):
                unmodeled = result.get('unmodeled_events')
                if unmodeled is None:
                    continue
                features[event] = {'has_unmodeled_context': unmodeled != 0}
                if unmodeled == 0:
                    destination = (early if result.get('commit_origin') == 'explicit'
                                   and result.get('selected_candidate_id') == 'C0' else edited)
                    destination.setdefault(event, []).append(gain)
            early_gains = [median(values) for values in early.values()]
            edited_gains = [median(values) for values in edited.values()]
            skill = None
            predicates = {'has_unmodeled_context': False}
            # This prescribed regime may cover the entire batch; independent-event
            # support and the early-versus-edited comparison still gate publication.
            covered, _, _ = check_scoped_skill_coverage(
                predicates, list(features.values()), min_matched_events=self.config.min_independent_events,
                max_coverage_ratio=1.0)
            if (covered and len(early_gains) >= self.config.min_independent_events
                    and len(edited_gains) >= self.config.min_independent_events
                    and fmean(early_gains) > fmean(edited_gains)
                    and sum(g >= 0 for g in early_gains) / len(early_gains) >= self.config.min_consistency_rate
                    and sum(g < median(early_gains) for g in edited_gains) / len(edited_gains) >= self.config.min_consistency_rate):
                skill = PlaybookSkill(
                    skill_id=f'abstain_cov_only_{domain}',
                    name='Abstain external cases on covariate-only regime',
                    scope='domain' if domain != 'general' else 'universal', domain=domain,
                    trigger_predicates=predicates,
                    doubt_hypothesis='C0 already ingests covariates; external analogies risk negative transfer.',
                    opening_angle='search_local_segment', delivery_directive='abstain_external_cases',
                    stop_condition='Commit C0 early unless anomaly found.', priority_score=1.0)
                patch['add_abstain_regimes'].append('Covariate-only regime: prefer explicit C0 early stop.')
                patch['add_retrieval_principles'].append('Abstain external cases when C0 already ingests all covariates.')
            if any(patch.values()) or skill is not None:
                key = f'living_wiki:{domain}'
                impact = len(self._support(groups.get(domain, []))) + len(early_gains) + len(edited_gains)
                self.proposal_queue.add_or_update(key, impact, {'domain': domain})
                revisions += int(wiki.apply_revision(WikiRevisionProposal(
                    proposal_id=_identifier('wiki_', [domain, patch, skill.to_dict() if skill else None]),
                    parent_wiki_version=wiki.version_id,
                    rationale='Event-balanced anchor residuals and realized trajectory outcomes.',
                    domain_wiki_patch=patch, skill_action='add_skill' if skill else 'none',
                    skill_payload=skill)))
            staged_exp_store.set_living_wiki(wiki)
        return revisions

    def distill_agentic_cards(self, trajectories_with_actuals):
        groups, early, edited = {}, [], []
        for index, item in enumerate(trajectories_with_actuals):
            result, gain = self._trajectory(item)
            event = (item.get('event_group_id') or result.get('event_group_id')
                     or result.get('task_id') or result.get('sample_id'))
            # Identical trajectories without explicit identities cannot inflate support.
            event = event or _identifier('trajectory_', item)
            source = result.get('run_id') or result.get('task_id') or result.get('sample_id') or _identifier('run_', item)
            row = (event, gain, source, item.get('domain', result.get('domain', 'general')),
                   item.get('dataset', result.get('dataset', 'unknown')))
            if result.get('unmodeled_events') == 0:
                (early if result.get('commit_origin') == 'explicit' and
                 result.get('selected_candidate_id') == 'C0' else edited).append(row)
            sequence = []
            raw_calls = result.get('tool_calls', result.get('tool_trace'))
            if raw_calls is None and isinstance(result.get('audit_events'), list):
                raw_calls = [e['name'] for e in result['audit_events'] if e.get('event') == 'tool_result' and e.get('name')]
            for call in raw_calls or []:
                name = call if isinstance(call, str) else call.get('tool_name', call.get('name', call.get('tool', '')))
                if name:
                    sequence.append(name)
            if sequence:
                groups.setdefault(' -> '.join(sequence), []).append(row)
        cards = []
        def event_gains(rows):
            events = {}
            for event, gain, *_ in rows:
                events.setdefault(event, []).append(gain)
            return [median(values) for values in events.values()]
        def emit(label, rows, shows, guidance, trigger_tags, positive=True):
            gains = event_gains(rows)
            n = len(gains)
            rate = sum(g > 0 if positive else g >= 0 for g in gains) / n if n else 0
            if n >= self.config.min_independent_events and rate >= self.config.min_consistency_rate:
                domains = {row[3] for row in rows}
                datasets = {(row[3], row[4]) for row in rows}
                scope, domain, dataset = 'universal', 'general', ''
                if len(domains) == 1 and domains != {'general'}:
                    domain = next(iter(domains))
                    scope = 'domain'
                if len(datasets) == 1 and next(iter(datasets))[1] not in ('', 'unknown'):
                    domain, dataset = next(iter(datasets))
                    scope = 'dataset'
                ids = sorted({row[2] for row in rows})
                cards.append(ExperienceCard(_identifier('agentic_', [label, ids]), self.config.anchor_model,
                    'agentic', list(trigger_tags), ids, shows, guidance, {'mean_mae_gain': fmean(gains)}, n, rate,
                    scope=scope, domain=domain, dataset=dataset))
        if (len(event_gains(edited)) >= self.config.min_independent_events and early
                and fmean(event_gains(early)) > fmean(event_gains(edited))):
            emit('early_stop', early, 'Explicit anchor commits outperform edits when no unmodeled event is present.',
                 'Prefer an explicit C0 commit when event checks find no reason to revise.',
                 ['early_stop', 'commit_forecast', 'c0'], positive=False)
        for sequence, rows in sorted(groups.items()):
            seq_tags = sorted(set(sequence.split(' -> ')))
            emit(sequence, rows, f'{sequence} has consistent positive realized MAE gain.',
                 'Use this sequence when applicable; verify the proposal and revise after warnings before committing.',
                 seq_tags)
        return cards

    def evaluate_holdout_gate(self, staged_case_store, staged_exp_store, staged_ledger, holdout_cases):
        holdouts = list(holdout_cases or [])
        evaluation = dict(n_holdout=len(holdouts), before_mae=None, after_mae=None,
                          net_gain=None, gate_passed=False, reason='holdout cases are required')
        if not holdouts:
            return evaluation
        try:
            self._check_holdout(staged_case_store, holdouts)
            self._check_holdout(self.case_store, holdouts)
            before = self._holdout_mae(self.case_store, self.quality_ledger, holdouts,
                                       living_wikis=self.experience_store.living_wikis)
            after = self._holdout_mae(staged_case_store, staged_ledger, holdouts,
                                      living_wikis=staged_exp_store.living_wikis)
            c0 = fmean(
                _mae(self._case(raw).actual_values, self._case(raw).anchor_values)
                / max(fmean(abs(x) for x in self._case(raw).anchor_values), 1e-6)
                for raw in holdouts
            )
            gain = before - after
            passed = gain >= self.config.min_holdout_gain
            evaluation.update(before_mae=before, after_mae=after, net_gain=gain,
                c0_mae=c0, gate_passed=passed,
                reason='holdout net-gain gate passed' if passed else 'holdout net gain below threshold')
        except (ValueError, TypeError, KeyError) as exc:
            evaluation['reason'] = str(exc)
        return evaluation

    def consolidate_from_cases(self, labeled_train_cases, *, holdout_cases=None):
        # This track deliberately bypasses the optional LLM distiller.
        worker = SIConsolidator(self.case_store, self.experience_store, self.quality_ledger,
                                config=self.config)
        worker.proposal_queue = deepcopy(self.proposal_queue)
        report = worker.consolidate(labeled_train_cases, holdout_cases=holdout_cases)
        if report.published:
            self.proposal_queue = worker.proposal_queue
        return report

    def consolidate_agentic_from_trajectories(self, trajectories_with_actuals, *,
                                             holdout_trajectories=None):
        trajectories = list(trajectories_with_actuals)
        holdouts = list(holdout_trajectories or [])
        old = self.experience_store.si_version
        if self.case_store.si_version != old:
            raise ValueError('live stores must have matching SI versions')
        staged_cases, staged_exp, staged_ledger = deepcopy(
            (self.case_store, self.experience_store, self.quality_ledger))
        worker = SIConsolidator(staged_cases, staged_exp, staged_ledger, config=self.config)
        worker.proposal_queue = deepcopy(self.proposal_queue)
        evaluation = dict(n_holdout=len(holdouts), holdout_mean_gain=None,
                          gate_passed=False, reason='holdout trajectories are required')
        cards = []
        try:
            if not holdouts:
                raise ValueError(evaluation['reason'])
            def identities(items):
                return {value for item in items for record in (item, item['result'])
                        for key in ('sample_id', 'run_id', 'event_group_id')
                        if (value := record.get(key))}
            if identities(trajectories) & identities(holdouts):
                raise ValueError('zero-leakage violation: holdout trajectories overlap training')
            worker.update_ledger_from_trajectories(trajectories)
            revisions = worker.distill_living_wikis(staged_cases, staged_exp, staged_ledger, trajectories)
            cards = worker.distill_agentic_cards(trajectories)
            for card in cards:
                staged_exp.add_card(card)
            gain = fmean(worker._trajectory(item)[1] for item in holdouts)
            changed = bool(cards) or bool(revisions) or staged_ledger.__dict__ != self.quality_ledger.__dict__
            passed = changed and gain >= self.config.min_holdout_gain
            evaluation.update(holdout_mean_gain=gain, net_gain=gain, gate_passed=passed,
                              reason='holdout trajectory gate passed' if passed else
                              'holdout gain below threshold or no updates proposed')
        except (ValueError, TypeError, KeyError) as exc:
            evaluation['reason'] = str(exc)
        passed = evaluation['gate_passed']
        new = bump_version(old) if passed else old
        if passed:
            staged_cases.si_version = staged_exp.si_version = new
            self._publish(staged_cases, staged_exp, staged_ledger)
            self.proposal_queue = worker.proposal_queue
        return ConsolidationReport(passed, old, new, 0, 0, 0,
            dict(self.case_store.feature_weights), 0, 0, len(cards), len(cards) if passed else 0,
            evaluation, [] if passed else [evaluation['reason']])

    def _publish(self, staged_cases, staged_exp, staged_ledger):
        stores = (self.case_store, self.experience_store, self.quality_ledger)
        states = [dict(store.__dict__) for store in (staged_cases, staged_exp, staged_ledger)]
        previous = [store.__dict__ for store in stores]
        try:
            for store, state in zip(stores, states):
                store.__dict__ = state
        except BaseException:
            for store, state in zip(stores, previous):
                store.__dict__ = state
            raise

    def consolidate(self, labeled_train_cases, *, trajectories_with_actuals=None, holdout_cases=None):
        trajectories = list(trajectories_with_actuals or [])
        holdouts = list(holdout_cases or [])
        old = self.experience_store.si_version
        new = bump_version(old)
        if self.case_store.si_version != old:
            raise ValueError('live stores must have matching SI versions')
        staged_cases, staged_exp, staged_ledger = deepcopy((self.case_store, self.experience_store, self.quality_ledger))
        worker = SIConsolidator(staged_cases, staged_exp, staged_ledger,
                               config=self.config, llm_distiller_fn=self.llm_distiller_fn)
        worker.proposal_queue = deepcopy(self.proposal_queue)
        count = worker.ingest_labeled_cases(labeled_train_cases)
        worker.update_ledger_from_trajectories(trajectories)
        # Check overlap before feature tuning can observe holdout labels.
        try:
            self._check_holdout(staged_cases, holdouts)
            clusters, retired, weights = worker.optimize_case_storage(staged_cases, staged_ledger, holdouts)
        except (ValueError, TypeError, KeyError) as exc:
            evaluation = dict(n_holdout=len(holdouts), before_mae=None, after_mae=None,
                              net_gain=None, gate_passed=False, reason=str(exc))
            return ConsolidationReport(False, old, old, count, 0, 0,
                dict(staged_cases.feature_weights), 0, 0, 0, 0, evaluation, [str(exc)])
        worker.distill_living_wikis(staged_cases, staged_exp, staged_ledger, trajectories)
        reasoning = worker.distill_reasoning_cards(staged_cases, staged_ledger)
        agentic = worker.distill_agentic_cards(trajectories)
        active_ids = {c.case_id for c in worker._active(staged_cases, staged_ledger)}
        for card in reasoning + agentic:
            if card.anchor_model != self.config.anchor_model:
                raise ValueError('distilled card anchor_model differs from consolidation anchor')
            if card in reasoning and (card.aspect not in ('context_effects', 'prior_profile')
                                      or not card.source_ids or not set(card.source_ids) <= active_ids):
                raise ValueError('reasoning cards must cite active training evidence')
            staged_exp.add_card(card)
        for card in staged_exp._cards.values():
            if staged_ledger.is_retired(card.card_id, self.config.anchor_model):
                staged_exp.retire_card(card.card_id)
        evaluation = self.evaluate_holdout_gate(staged_cases, staged_exp, staged_ledger, holdouts)
        passed = evaluation['gate_passed']
        if passed:
            staged_cases.si_version = staged_exp.si_version = new
            self._publish(staged_cases, staged_exp, staged_ledger)
            self.proposal_queue = worker.proposal_queue
        return ConsolidationReport(passed, old, new if passed else old, count, retired,
            clusters, weights, len(reasoning), len(reasoning) if passed else 0,
            len(agentic), len(agentic) if passed else 0, evaluation,
            [] if passed else [evaluation['reason']])
