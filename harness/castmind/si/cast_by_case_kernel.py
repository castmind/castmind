"""Origin-visible case retrieval and event-balanced residual synthesis."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, is_dataclass
from statistics import fmean, median, pstdev

from castmind.contract import make_si_envelope
from castmind.si.living_wiki import LivingWikiStore, evaluate_predicates, resolve_context_filter
from castmind.si.quality_ledger import QualityLedger


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _tokens(value) -> set[str]:
    return set(re.findall(r'\w+', str(value).lower()))


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * max(0.0, min(1.0, q))
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _clean(seq):
    return [float(x) for x in (seq or []) if _finite(x)]


def _z_normalize(seq):
    values = _clean(seq)
    if not values:
        return []
    mean, std = fmean(values), pstdev(values)
    return [0.0] * len(values) if std < 1e-9 else [(x - mean) / std for x in values]


def _resample_linear(seq, target_len):
    values = _clean(seq)
    if target_len <= 0 or not values:
        return []
    if target_len == 1:
        return [values[0]]
    return [_quantile(values, i / (target_len - 1)) for i in range(target_len)]


def _cosine_similarity(a, b):
    if not a or len(a) != len(b):
        return 0.0
    denom = math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(x*x for x in b))
    if denom < 1e-12:
        return 1.0 if all(abs(x-y) < 1e-9 for x, y in zip(a, b)) else 0.0
    return max(-1.0, min(1.0, sum(x*y for x, y in zip(a, b)) / denom))


def _l2_distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b))) if len(a) == len(b) else math.inf


def _slope_norm(seq, scale):
    return (seq[-1] - seq[0]) / max(scale, 1e-6) if seq else 0.0


def _case_history(case):
    return getattr(case, 'history_values', None) or (case.metadata or {}).get('history_values', [])


def _case_quantiles(case):
    meta = _get(case, 'metadata', {}) or {}
    return tuple(_get(case, key) or meta.get(key)
                 for key in ('anchor_q10', 'anchor_q90'))


def _case_known_context(case):
    known = getattr(case, 'known_context', None) or (case.metadata or {}).get('known_context') or {}
    return dict(known, domain=case.domain, dataset=case.dataset, entity_id=case.entity_id,
                context_tags=list(case.context_tags))


def _coverage(workbench):
    anchor = _get(workbench, 'anchor_result')
    return (_get(workbench, 'anchor_context_coverage') or _get(workbench, 'context_coverage')
            or _get(anchor, 'context_coverage') or _get(workbench, 'anchor_coverage') or {})


def extract_task_features(task, workbench) -> dict:
    contexts = _get(task, 'contexts', []) or []
    known = _get(task, 'known_context', {}) or {}
    tags = _get(task, 'context_tags', []) or []
    if not tags and contexts:
        tags = [str(_get(c, 'name', '') or _get(c, 'kind', '')) for c in contexts
                if str(_get(c, 'kind', '')).lower() != 'covariate']
        tags = [tag for tag in tags if tag]
    coverage = _coverage(workbench)
    missing = _get(coverage, 'unmodeled_ids')
    ingested = _get(coverage, 'ingested_ids', []) or []
    if missing is not None:
        unmodeled = bool(missing)
        count = len(missing)
    elif contexts:
        count = sum(str(_get(c, 'kind', '')).lower() != 'covariate' for c in contexts)
        unmodeled = bool(count)
    else:
        hints = tags or [_get(task, 'context_summary', '')]
        if isinstance(hints, str):
            hints = [hints]
        count = sum(bool(str(t).strip()) and str(t).strip().lower() not in ('general', 'covariate')
                    for t in hints)
        unmodeled = bool(count) or known.get('has_unmodeled_context') is True
        count = max(count, int(unmodeled))
    result = dict(domain=_get(task, 'domain', 'general'), dataset=_get(task, 'dataset', ''),
                  entity_id=_get(task, 'entity_id', ''), has_unmodeled_context=unmodeled,
                  unmodeled_context_count=count, ingested_covariate_count=len(ingested),
                  context_tags=tags)
    for key, value in known.items():
        if value is None or isinstance(value, (str, bool)) or _finite(value):
            result.setdefault(key, value)
    return result


def _scale(values, fallback=1.0):
    finite = _clean(values)
    return max(fmean(abs(x) for x in finite), 1e-6) if finite else fallback


def _event_id(case):
    return _get(case, 'event_group_id') or case.case_id


def _norm_residuals(case, fallback=1.0):
    scale = _scale(case.anchor_values, fallback)
    return [max(-3.0, min(3.0, x / scale)) if _finite(x) else None for x in case.residuals]


def _stage_coverage(case, lo, hi):
    q10, q90 = _case_quantiles(case)
    actual = _get(case, 'actual_values', []) or []
    if hi <= lo or any(v is None or len(v) < hi for v in (q10, q90, actual)):
        return None
    if not all(_finite(x) for v in (q10, q90, actual) for x in v[lo:hi]):
        return None
    return float(fmean(q10[lo:hi]) <= fmean(actual[lo:hi]) <= fmean(q90[lo:hi]))


def compute_group_residual_summary(task_anchor_values, cases, *, horizon: int,
                                   task_anchor_q10=None, task_anchor_q90=None) -> dict:
    cases = list(cases)
    task_scale = _scale(task_anchor_values)
    groups = {}
    for case in cases:
        groups.setdefault(_event_id(case), []).append(case)
    n = len(groups)
    shrinkage = n / (n + 3.0) if n else 0.0
    result = dict(window_count=len(cases), independent_event_count=n, shrinkage_weight=shrinkage,
                  task_scale=task_scale, stages={}, step_q10=[0.0]*max(0, horizon),
                  step_median_shrunk=[0.0]*max(0, horizon), step_q90=[0.0]*max(0, horizon),
                  recommended_step_width_scales=None)
    if not n or horizon <= 0:
        return result
    normalized = {id(c): _norm_residuals(c, task_scale) for c in cases}
    mid = max(1, horizon // 2)
    for name, (lo, hi) in dict(early_stage=(0, mid), late_stage=(mid, horizon),
                               full_window=(0, horizon)).items():
        event_norms, coverages = [], []
        for episodes in groups.values():
            means, covered = [], []
            for c in episodes:
                values = [x for x in normalized[id(c)][lo:hi] if x is not None]
                if values:
                    means.append(fmean(values))
                cov = _stage_coverage(c, lo, hi)
                if cov is not None:
                    covered.append(cov)
            if means:
                event_norms.append(median(means))
            if covered:
                coverages.append(fmean(covered))
        med_norm = median(event_norms) if event_norms else 0.0
        projected = sorted(x * task_scale for x in event_norms)
        agreement = (max(sum(x > 0 for x in event_norms), sum(x < 0 for x in event_norms),
                         sum(x == 0 for x in event_norms)) / len(event_norms)) if event_norms else 0.0
        result['stages'][name] = dict(median_normalized=med_norm, median_projected=med_norm*task_scale,
                                    median_shrunk=med_norm*task_scale*shrinkage,
                                    q10=_quantile(projected, .1), q90=_quantile(projected, .9),
                                    sign_agreement=agreement,
                                    prior_cov80=fmean(coverages) if coverages else None)
    widths = []
    for s in range(horizon):
        vals, ratios = [], []
        for episodes in groups.values():
            ev_vals, ev_ratios = [], []
            for c in episodes:
                residual = normalized[id(c)]
                if s < len(residual) and residual[s] is not None:
                    ev_vals.append(residual[s] * task_scale)
                low, high = _case_quantiles(c)
                actual, anchor = _get(c, 'actual_values', []) or [], c.anchor_values
                if all(v is not None and len(v) > s and _finite(v[s]) for v in (low, high, actual, anchor)):
                    if high[s] > low[s]:
                        ev_ratios.append(abs(actual[s]-anchor[s]) / max((high[s]-low[s])/2, 1e-6))
            if ev_vals:
                vals.append(median(ev_vals))
            if ev_ratios:
                ratios.append(median(ev_ratios))
        vals.sort()
        shrunk = median(vals)*shrinkage if vals else 0.0
        result['step_median_shrunk'][s] = shrunk
        result['step_q10'][s] = min(_quantile(vals, .1), shrunk)
        result['step_q90'][s] = max(_quantile(vals, .9), shrunk)
        widths.append(max(.75, min(2.5, 1+shrinkage*(_quantile(sorted(ratios), .8)-1)))
                      if len(ratios) >= 2 else None)
    if any(x is not None for x in widths):
        result['recommended_step_width_scales'] = [1.0 if x is None else x for x in widths]
    return result


class SixAngleCaseEngine:
    ANGLE_NAMES = ('search_global_similar', 'search_local_segment', 'search_event_impact',
                   'search_prior_failures', 'search_entity_history', 'inspect_case_detail')

    def __init__(self, eligible_cases, *, living_wiki: LivingWikiStore | None = None,
                 quality_ledger: QualityLedger | None = None, anchor_model: str = 'chronos3_base',
                 embeddings: dict | None = None, feature_weights: dict | None = None,
                 living_wikis: dict[str, LivingWikiStore] | None = None):
        self.living_wiki, self.quality_ledger, self.anchor_model = living_wiki, quality_ledger, anchor_model
        self.living_wikis = dict(living_wikis or {})
        self.cases = [c for c in eligible_cases
                      if (living_wiki is None or living_wiki.case_weight(c.case_id) > 0)
                      and (quality_ledger is None or not quality_ledger.is_retired(c.case_id, anchor_model))]
        self.embeddings = embeddings or {}
        self.feature_weights = dict(feature_weights or {})

    def _case_quality_mult(self, case_id) -> float:
        wiki = self.living_wiki.case_weight(case_id) if self.living_wiki else 1.0
        ledger = self.quality_ledger.effective_weight(case_id, self.anchor_model) if self.quality_ledger else 1.0
        return wiki * ledger

    def _filter_by_domain_and_predicates(self, cases, task_features, context_filter=None, same_entity_only=False):
        cases = list(cases)
        domain = task_features.get('domain', 'general')
        if domain != 'general':
            cases = [c for c in cases if c.domain in ('general', domain)]
            exact = [c for c in cases if c.domain == domain]
            cases = exact or cases
        if same_entity_only:
            cases = [c for c in cases if c.entity_id and c.entity_id == task_features.get('entity_id')]
        if context_filter:
            predicates = resolve_context_filter(context_filter, task_features)
            cases = [c for c in cases if evaluate_predicates(predicates, _case_known_context(c))]
        return cases

    def _dedup_scored(self, scored_pairs, limit):
        best = {}
        for score, case in scored_pairs:
            key = _event_id(case)
            if key not in best or score > best[key][0]:
                best[key] = (score, case)
        return sorted(best.values(), key=lambda pair: (-pair[0], str(pair[1].case_id)))[:max(0, limit)]

    def _task_history_and_anchor(self, task, workbench):
        history = _get(task, 'history_values')
        if history is None:
            history = _get(task, 'history', [])
            if not isinstance(history, (list, tuple)):
                history = _get(history, 'values', [])
        anchor_result = _get(workbench, 'anchor_result', {})
        anchor = (_get(workbench, 'c0') or _get(workbench, 'C0')
                  or _get(workbench, 'anchor_values'))
        if anchor is None and not isinstance(workbench, dict) and callable(getattr(workbench, 'get', None)):
            try:
                anchor = workbench.get('C0').values
            except (KeyError, ValueError, AttributeError):
                pass
        if anchor is None:
            anchor = _get(anchor_result, 'values', _get(anchor_result, 'median', []))
        if not isinstance(anchor, (list, tuple)):
            anchor = _get(anchor, 'values', [])
        anchor = list(anchor or [])
        horizon = (_get(task, 'horizon') or _get(workbench, 'horizon')
                   or len(_get(_get(task, 'axis', {}), 'forecast', []) or []) or len(anchor))
        return _clean(history), anchor, max(0, int(horizon))

    def _stats_similarity(self, a_stats, b_stats):
        differences = []
        for key, a in (a_stats or {}).items():
            b = _get(b_stats, key)
            if _finite(a) and _finite(b):
                weight = self.feature_weights.get(key, 1.0)
                differences.append((weight, abs(a-b)/max(abs(a), abs(b), 1e-6)))
        total = sum(w for w, _ in differences)
        return 1/(1+sum(w*d for w, d in differences)/total) if total > 0 else 0.0

    def _shape_score(self, task, history, case, method='shape'):
        if method in ('embedding', 'embeddings'):
            a = _get(task, 'embedding') or self.embeddings.get(_get(task, 'task_id', ''))
            b = self.embeddings.get(case.case_id)
            if a and b:
                return (1+_cosine_similarity(a, b))/2
        other = _clean(_case_history(case))
        if history and other:
            a, b = (_z_normalize(_resample_linear(v, 32)) for v in (history, other))
            return 1/(1+_l2_distance(a, b)/math.sqrt(32))
        return self._stats_similarity(_get(task, 'history_stats', {}), _get(case, 'history_stats', {}))

    def _result(self, angle, task, workbench, pool, scored):
        reps = [c for _, c in scored]
        _, anchor, horizon = self._task_history_and_anchor(task, workbench)
        return dict(angle=angle, eligible_pool_size=len(pool),
                    group_summary=compute_group_residual_summary(anchor, reps, horizon=horizon),
                    cases=[dict(case_id=c.case_id, event_group_id=_event_id(c), score=score) for score, c in scored],
                    rep_objects=reps)

    def search_global_similar(self, task, workbench, *, method='shape', top_k=5,
                              context_filter=None, same_entity_only=False):
        pool = self._filter_by_domain_and_predicates(self.cases, extract_task_features(task, workbench),
                                                   context_filter, same_entity_only)
        history, _, _ = self._task_history_and_anchor(task, workbench)
        scored = [(self._shape_score(task, history, c, method)*self._case_quality_mult(c.case_id), c) for c in pool]
        return self._result('search_global_similar', task, workbench, pool, self._dedup_scored(scored, top_k))

    def search_local_segment(self, task, workbench, *, window_steps=12, top_k=5, match_level=True,
                             context_filter=None, same_entity_only=False):
        pool = self._filter_by_domain_and_predicates(self.cases, extract_task_features(task, workbench),
                                                   context_filter, same_entity_only)
        history, _, _ = self._task_history_and_anchor(task, workbench)
        recent = history[-max(1, window_steps):]
        scored = []
        for c in pool:
            other = _clean(_case_history(c))[-max(1, window_steps):]
            if recent and other:
                a, b = (_z_normalize(_resample_linear(v, 32)) for v in (recent, other))
                shape = 1/(1+_l2_distance(a, b)/math.sqrt(32))
                slope = 1/(1+abs(_slope_norm(recent, _scale(recent))-_slope_norm(other, _scale(other))))
                level = 1/(1+abs(fmean(recent)-fmean(other))/max(_scale(recent), _scale(other)))
                score = .55*shape + .25*slope + (.20*level if match_level else 0.0)
            else:
                score = self._stats_similarity(_get(task, 'history_stats', {}), _get(c, 'history_stats', {}))
            scored.append((score*self._case_quality_mult(c.case_id), c))
        return self._result('search_local_segment', task, workbench, pool, self._dedup_scored(scored, top_k))

    def search_event_impact(self, task, workbench, *, event_predicates=None, query_tokens=None, max_reps=4):
        features = extract_task_features(task, workbench)
        pool = self._filter_by_domain_and_predicates(self.cases, features, event_predicates)
        tokens = _tokens(query_tokens or features['context_tags'])
        if tokens:
            matched = [c for c in pool if tokens & _tokens((c.context_tags, c.context_summary))]
            pool = matched if matched else (pool if event_predicates is not None else [])
        elif event_predicates is None:
            pool = []
        values = [(self._mean_residual(c), c) for c in pool]
        event_values = {}
        for value, c in values:
            event_values.setdefault(_event_id(c), []).append(value)
        center = median([median(v) for v in event_values.values()]) if event_values else 0.0
        scored = [(self._case_quality_mult(c.case_id)/(1+abs(value-center)), c) for value, c in values]
        selected = self._dedup_scored(scored, max_reps)
        opposites = [(abs(value), c) for value, c in values if value*center < 0]
        counter = max(opposites, key=lambda p: p[0])[1] if opposites else None
        result = self._result('search_event_impact', task, workbench, pool, selected)
        result.update(representative_cases=result['cases'], counterexample_case=counter,
                      counterexample_id=counter.case_id if counter else None)
        return result

    @staticmethod
    def _mean_residual(case):
        values = [v for v in _norm_residuals(case) if v is not None]
        return fmean(values) if values else 0.0

    def search_prior_failures(self, task, workbench, *, top_k=4, context_filter=None):
        pool = self._filter_by_domain_and_predicates(self.cases, extract_task_features(task, workbench), context_filter)
        history, _, _ = self._task_history_and_anchor(task, workbench)
        nearest = sorted(pool, key=lambda c: self._shape_score(task, history, c, 'embedding'), reverse=True)[:40]
        scored = [(abs(self._mean_residual(c))*self._case_quality_mult(c.case_id), c) for c in nearest]
        return self._result('search_prior_failures', task, workbench, pool, self._dedup_scored(scored, top_k))

    def search_entity_history(self, task, workbench, *, top_k=5):
        pool = self._filter_by_domain_and_predicates(self.cases, extract_task_features(task, workbench), same_entity_only=True)
        def origin(c):
            value = c.origin_time
            return (1, value) if _finite(value) else (0, str(value))
        ordered = sorted(pool, key=origin, reverse=True)
        scored = [(float(len(ordered)-i), c) for i, c in enumerate(ordered)]
        return self._result('search_entity_history', task, workbench, pool, self._dedup_scored(scored, top_k))

    def inspect_case_detail(self, cases_by_id: dict, case_ids: list[str]) -> list[dict]:
        eligible = {c.case_id for c in self.cases}
        result = []
        for cid in case_ids:
            if cid not in eligible or cid not in cases_by_id:
                continue
            c = cases_by_id[cid]
            row = asdict(c) if is_dataclass(c) else dict(vars(c))
            horizon, scale = len(c.residuals), _scale(c.anchor_values)
            stages, coverage = {}, {}
            for name, (lo, hi) in dict(early=(0, max(1, horizon//2)),
                                       late=(max(1, horizon//2), horizon), full=(0, horizon)).items():
                raw = _clean(c.residuals[lo:hi])
                stages[name] = dict(raw=fmean(raw) if raw else 0.0,
                                    normalized=fmean(raw)/scale if raw else 0.0)
                coverage[name] = _stage_coverage(c, lo, hi)
            wiki = self.living_wiki.case_ledger.get(cid) if self.living_wiki else None
            ledger = self.quality_ledger.get(cid, self.anchor_model) if self.quality_ledger else None
            row.update(stage_residuals=stages, prior_cov80=coverage, history_tail=_clean(_case_history(c))[-16:],
                       track_record=dict(living_wiki=asdict(wiki) if wiki is not None else None,
                                         quality_ledger=asdict(ledger) if ledger is not None else None))
            result.append(row)
        return result

    def synthesize_findings(self, task, workbench, *, query=None, max_findings=3, si_version='default') -> dict:
        features = extract_task_features(task, workbench)
        if self.living_wiki is None:
            wiki = self.living_wikis.get(features['domain']) or self.living_wikis.get('general')
            if wiki is not None:
                return SixAngleCaseEngine(
                    self.cases, living_wiki=wiki, quality_ledger=self.quality_ledger,
                    anchor_model=self.anchor_model, embeddings=self.embeddings,
                    feature_weights=self.feature_weights).synthesize_findings(
                        task, workbench, query=query, max_findings=max_findings, si_version=si_version)
        skills = (self.living_wiki.match_skills(features, domain=features['domain'], dataset=features['dataset'])
                  if self.living_wiki else [])
        top = skills[0] if skills else None
        hint = 'Use inspect_case_ids with source_ids to inspect eligible evidence.'
        if top and top.delivery_directive == 'abstain_external_cases':
            finding = dict(source_ids=[top.skill_id], what_it_shows=f'[{top.skill_id}] calls for abstention from external cases.',
                           transferable_guidance='Abstain from external case adjustments; retain C0 and inspect origin-visible evidence.',
                           confidence=dict(level='low', score=0.0, basis=f'Abstention directive from [{top.skill_id}].'))
            return make_si_envelope(si_version, [finding] if max_findings > 0 else [], status='ok', drilldown_hint=hint)
        tokens, opening = _tokens(query or ''), top.opening_angle if top else None
        angles = []
        if features['has_unmodeled_context'] or tokens & {'event', 'shock', 'holiday', 'promo', 'promotion', 'meal', 'storm', 'outage', 'spike', 'drop'} or opening == 'search_event_impact':
            angles.append('search_event_impact')
        if features['entity_id'] and any(c.entity_id == features['entity_id'] for c in self.cases):
            angles.append('search_entity_history')
        if tokens & {'fail', 'failure', 'error', 'blindspot', 'blind_spot', 'risk', 'surprise', 'miss'} or opening == 'search_prior_failures':
            angles.append('search_prior_failures')
        history, anchor, horizon = self._task_history_and_anchor(task, workbench)
        angles.append('search_local_segment' if history else 'search_global_similar')
        if opening in angles:
            angles.remove(opening)
            angles.insert(0, opening)
        findings, seen = [], set()
        ledger = self.quality_ledger if self.quality_ledger is not None else QualityLedger()
        for angle in angles:
            if len(findings) >= max(0, max_findings):
                break
            args = dict(query_tokens=tokens | _tokens(features['context_tags'])) if angle == 'search_event_impact' else {}
            result = getattr(self, angle)(task, workbench, **args)
            reps = result['rep_objects']
            ids = frozenset(_event_id(c) for c in reps)
            if not reps or ids <= seen:
                continue
            seen.update(ids)
            summary = compute_group_residual_summary(anchor, reps, horizon=horizon)
            stage = summary['stages'].get('full_window', {})
            agreement = stage.get('sign_agreement', 0.0)
            sources = [c.case_id for c in reps]
            counter = result.get('counterexample_id')
            if counter and counter not in sources:
                sources.append(counter)
            confidence = ledger.calibrate_confidence(.65, [c.case_id for c in reps], anchor_model=self.anchor_model,
                                                     independent_events=summary['independent_event_count'], sign_agreement=agreement)
            confidence = dict(confidence)
            finding = dict(source_ids=sources,
                           what_it_shows=f"{angle}: {summary['independent_event_count']} independent events; full-window sign agreement {agreement:.0%}.",
                           transferable_guidance='Treat the event-balanced, shrunk residual profile as a hypothesis; verify against origin-visible context before adjusting C0.',
                           confidence=confidence)
            dataset = features.get('dataset', '')
            cross = bool(dataset and dataset != 'unknown' and reps and all(c.dataset != dataset for c in reps))
            if cross and not features['has_unmodeled_context']:
                confidence['score'] = min(confidence['score'], .35)
                confidence['level'] = 'low'
                confidence['basis'] += ' Cross-dataset numeric transfer suppressed (covariate-only task ingested by C0).'
                finding['transferable_guidance'] = 'Do NOT apply cross-dataset numeric residual shifts when all task covariates are already ingested by C0; use these cases only for qualitative checks.'
            elif agreement < 0.65:
                confidence['score'] = min(confidence['score'], .39)
                confidence['level'] = 'low'
                confidence['basis'] += f' Numeric residual shift suppressed due to mixed residual directions ({agreement:.0%} sign agreement < 65%).'
                finding['transferable_guidance'] = 'Historical residuals have mixed signs; do NOT apply a directional numeric shift from these cases alone—keep C0 unless current context proves a specific shock.'
            else:
                quant = dict(q10=summary['step_q10'], median=summary['step_median_shrunk'], q90=summary['step_q90'],
                             independent_events=summary['independent_event_count'], sign_agreement=agreement,
                             stage_bias={key: dict(median_shrunk=value['median_shrunk'], sign_agreement=value['sign_agreement'])
                                         for key, value in summary['stages'].items()}, angle=angle, counterexample_id=counter)
                if summary['recommended_step_width_scales'] is not None:
                    quant['recommended_step_width_scales'] = summary['recommended_step_width_scales']
                finding['quant_hint'] = quant
            if counter:
                finding['what_it_shows'] += f' Counterexample {counter} has an opposite-sign residual.'
                finding['transferable_guidance'] += f' Inspect counterexample {counter} before transferring the majority direction.'
            findings.append(finding)
        return make_si_envelope(si_version, findings[:max(0, max_findings)], status='ok' if findings else 'empty', drilldown_hint=hint)
