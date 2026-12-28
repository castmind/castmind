"""Frozen v7 tools, shared SI cards, and bounded initial context."""
import copy
from statistics import fmean, pstdev

from castmind.context_tools import context_category, extract_numeric_series, extract_records, axis_epoch
from castmind.history_tools import axis_label
from castmind.schema_codec import (array, boolean, canonical, digest, enum, finite, integer,
                          number, obj, require, string, tool, validate)

CONTRACT_VERSION = 'v7.0'
MAX_READ_POINTS = 96
MAX_CONTEXT_IDS = 8
EXCLUSIVE_TOOLS = ('commit_forecast',)
FROZEN_TOOL_NAMES = (
    'read_history', 'read_context', 'fetch_external_context', 'analyze_series',
    'analyze_context', 'run_reference_forecaster', 'query_knowledge', 'retrieve_cases',
    'query_reasoning_experience', 'query_agentic_experience', 'simulate_forecast',
    'verify_forecast', 'commit_forecast',
)

FORECAST_OP_SCHEMA = obj(dict(
    op=enum('set_zero', 'set_value', 'scale', 'shift', 'ramp', 'impulse_response',
            'apply_case_residual', 'blend_candidates', 'patch_points'),
    scope=enum('global', 'spans', 'indices', 'condition'),
    spans=array(array(integer(), 2, 2), 1), indices=array(integer(), 1, 100000),
    condition=obj(dict(context_id=integer(), operator=enum('==', '!=', '<', '<=', '>', '>='), threshold=number())),
    factor=number(), delta=number(), value=number(), start_factor=number(), end_factor=number(),
    start_delta=number(), end_delta=number(), peak_step=integer(), amplitude=number(),
    start_step=integer(), end_step=integer(), other_candidate_id=string(),
    weight=dict(number(), minimum=0, maximum=1), residual_profile=array(number(), 1, 100000),
    points=array(obj(dict(step=integer(), value=number())), 1, 100000),
), required=['op'])

# Conditional requirements (value interval or scale) are checked by the reference adapter.
OVERRIDE_SCHEMA = obj(dict(context_id=integer(), start_step=integer(), end_step=integer(),
                           value=number(), scale=number()), required=['context_id'])


def _schemas():
    specs = [
        obj(dict(window=enum('recent', 'range'), start=integer(), count=integer(1, MAX_READ_POINTS)), []),
        obj(dict(ids=array(integer(), 1, MAX_CONTEXT_IDS), window=enum('forecast', 'history', 'all'),
                 align_with_candidate=string(), start=integer(), count=integer(1, MAX_READ_POINTS)), ['ids']),
        obj(dict(source=enum('news', 'weather', 'policy', 'operations', 'all'), query=string(),
                 time_range=obj(dict(start=string(), end=string())), location_or_entity=string()), ['source', 'query']),
        obj(dict(aspect=enum('all', 'dynamics', 'seasonality', 'decomposition', 'changepoints', 'anomalies')), []),
        obj(dict(mode=enum('screen', 'continuous', 'categorical', 'event_response'), id=integer(),
                 ids=array(integer(), 1, 16), field=string(), top_k=integer(1, 20),
                 pre_steps=integer(0, 48), post_steps=integer(1, 96)), ['mode']),
        obj(dict(model=enum('t0', 'granite', 'timestral', 'chronos2', 'seasonal_naive', 'ets', 'chronos3_whatif'),
                 reason=string(), covariate_overrides=array(OVERRIDE_SCHEMA, 1, 64)), ['model', 'reason']),
        obj(dict(query=string(), domain_hint=string(), top_k=integer(1, 5)), ['query']),
        obj(dict(query=string(), inspect_case_ids=array(string(), 1, 5), max_findings=integer(1, 5)), []),
        obj(dict(query=string(), aspect=enum('all', 'context_effects', 'prior_profile'), max_findings=integer(1, 5)), []),
        obj(dict(query=string(), max_findings=integer(1, 5)), []),
        obj(dict(base_candidate_id=string(), operations=array(FORECAST_OP_SCHEMA, 1, 6),
                 hypothesis=string(4096), counterfactual=boolean()), ['base_candidate_id', 'operations', 'hypothesis']),
        obj(dict(candidate_id=string(), compare_with=string()), ['candidate_id']),
        obj(dict(selected_candidate_id=string(), decision_summary=string(4096)), ['selected_candidate_id', 'decision_summary']),
    ]
    descriptions = [
        'Read a bounded window of observed target history using window, start, and count. '
        f'count must be 1..{MAX_READ_POINTS} per call; responses remain size-bounded. '
        'For more points, use window="range" and start=returned next_start.',
        'Read selected context ids over the forecast, history, or full window. '
        'Use align_with_candidate to inspect context alongside a registered forecast candidate. '
        f'ids must contain 1..{MAX_CONTEXT_IDS} distinct catalog IDs per call (this limits the number, '
        f'not the values, of IDs); split larger lists across calls. count must be 1..{MAX_READ_POINTS}; '
        'responses remain size-bounded. Continue from each returned next_start when needed. '
        'Historical reports appear separately with their own dates, not as future rows. '
        'For more report text use only that report ID and its character next_start as start, '
        'omitting window and align_with_candidate.',
        'Query external sources for relevant context using source and query, optionally bounded '
        'by time_range and location_or_entity.',
        'Analyze observed target dynamics, seasonality, decomposition, changepoints, or anomalies '
        'using aspect to focus the diagnostics.',
        'Screen context variables or analyze continuous, categorical, or event-response relationships '
        'with observed history using mode and context ids. '
        'mode="screen" uses optional ids (1..16 IDs; omit to screen numeric contexts). '
        'mode="continuous", "categorical", or "event_response" requires singular id; '
        'for example {"mode":"event_response","id":5}, not ids:[5]. '
        'Analyze multiple individual contexts with separate calls.',
        'Run a named forecaster for reference-only comparison, recording reason and optional '
        'covariate_overrides; its output is a workbench candidate, not final delivery.',
        'Query the externally imported knowledge base (domain manuals, business rules, or literature) '
        'by query and optional domain_hint, returning bounded top_k passages independent of SI cases.',
        'Retrieve analogous cases as SI self-synthesized findings using query and max_findings. '
        'Use inspect_case_ids to drill down into specific cases and their residual evidence.',
        'Query reusable reasoning experience by query and aspect, returning SI self-synthesized '
        'findings about context effects or prior profiles.',
        'Query reusable tool-use and decision experience, returning SI self-synthesized findings '
        'with evidence, guidance, and confidence bounded by max_findings.',
        'Apply declarative operations to base_candidate_id under a stated hypothesis and register '
        'the result in the workbench; counterfactual creates an explicit counterfactual branch.',
        'Run zero-leakage diagnostics on candidate_id using only observed history and available '
        'context, optionally comparing with another registered candidate via compare_with.',
        'Exclusively deliver the final forecast from the workbench by selecting selected_candidate_id '
        'and recording decision_summary. For STRONG_WARN cite the evidence, why C0 may miss its '
        'effect and the basis for direction, steps and magnitude. Call this tool alone.',
    ]
    return [tool(name, description, params)
            for name, description, params in zip(FROZEN_TOOL_NAMES, descriptions, specs, strict=True)]


def frozen_tool_schemas(tool_names=None):
    names = FROZEN_TOOL_NAMES if tool_names is None else tuple(tool_names)
    require(len(names) == len(set(names)) and set(names) <= set(FROZEN_TOOL_NAMES), 'unknown_or_duplicate_tool')
    by_name = {s['function']['name']: s for s in _schemas()}
    return [copy.deepcopy(by_name[name]) for name in names]


def contract_digest():
    return digest(dict(version=CONTRACT_VERSION, exclusive_tools=EXCLUSIVE_TOOLS, tools=frozen_tool_schemas()))


_FINDING_SCHEMA = obj(dict(
    source_ids=array(dict(type=['string', 'integer']), 1, 1000),
    what_it_shows=string(100000), transferable_guidance=string(100000),
    confidence=obj(dict(level=enum('high', 'medium', 'low'),
                        score=dict(number(), minimum=0, maximum=1), basis=string(100000))),
    quant_hint=dict(type=['object', 'array', 'string', 'number', 'null'], items={}),
), required=['source_ids', 'what_it_shows', 'transferable_guidance', 'confidence'])


def make_si_finding(source_ids, what_it_shows, transferable_guidance,
                    confidence_level, confidence_score, confidence_basis, quant_hint=None):
    result = dict(source_ids=list(source_ids), what_it_shows=what_it_shows,
                  transferable_guidance=transferable_guidance,
                  confidence=dict(level=confidence_level, score=confidence_score, basis=confidence_basis))
    if quant_hint is not None:
        result['quant_hint'] = copy.deepcopy(quant_hint)
    validate(result, _FINDING_SCHEMA)
    canonical(result)
    return result


def validate_si_envelope(payload):
    validate(payload, obj(dict(si_version=string(), status=string(),
                              findings=array(_FINDING_SCHEMA, 0, 1000),
                              drilldown_hint=string(100000), extra=dict(type='object')),
                          required=['si_version', 'status', 'findings']))
    canonical(payload)
    return payload


def make_si_envelope(si_version, findings, status='ok', drilldown_hint=None, extra=None):
    result = dict(si_version=si_version, findings=copy.deepcopy(findings), status=status)
    if drilldown_hint is not None:
        result['drilldown_hint'] = drilldown_hint
    if extra is not None:
        result['extra'] = copy.deepcopy(extra)
    return validate_si_envelope(result)


def build_turn0_context_brief(task, ingested_ids=None, char_budget=2600):
    """Budget is measured in canonical JSON characters; catalog metadata is never dropped.

    If mandatory metadata alone exceeds the budget, raise rather than silently violate it.
    The near-event window starts six delivered steps before the forecast origin.
    """
    require(type(char_budget) is int and char_budget > 0, 'invalid_char_budget')
    ingested = set(ingested_ids or [])
    axis = task['axis']
    kind = axis['kind']
    forecast = [axis_epoch(t, kind) for t in axis['forecast']]
    history = [axis_epoch(t, kind) for t in axis['history']]
    require(forecast and all(v is not None for v in forecast), 'invalid_forecast_axis')
    step = history[-1] - history[-2] if len(history) >= 2 else 1
    lo, hi = forecast[0] - 6 * step, forecast[-1] + step
    result = dict(background=[], events=[], covariates=[])
    event_previews = []
    for cid, item in enumerate(task.get('contexts', [])):
        category = context_category(item)
        row = dict(id=cid, name=item['name'], kind=item['kind'], ingested_by_y0=cid in ingested)
        if category == 'background':
            raw = item['value']
            text = raw if isinstance(raw, str) else canonical(raw)
            row.update(text=text if len(text) <= 400 else text[:250], truncated=len(text) > 400)
            result['background'].append(row)
        elif category == 'event':
            records = extract_records(item)
            near, historical = [], 0
            for time, value in records:
                epoch = axis_epoch(time, kind)
                historical += int(epoch is not None and epoch < forecast[0])
                if epoch is not None and lo <= epoch <= hi:
                    summary = ' '.join((value if isinstance(value, str) else canonical(value)).split())
                    near.append((epoch, f'{axis_label(time, kind)} {summary}'[:180]))
            row.update(near_forecast_count=len(near), historical_count=historical,
                       total_count=len(records), summaries=[])
            result['events'].append(row)
            for epoch, summary in near:
                event_previews.append((cid in ingested, abs(epoch - forecast[0]), cid, summary, row))
        else:
            records = extract_records(item)
            past, future = [], []
            for time, value in records:
                epoch = axis_epoch(time, kind)
                if epoch is not None and finite(value):
                    if epoch < forecast[0]:
                        past.append(value)
                    elif epoch <= forecast[-1]:
                        future.append(value)
            flags = []
            if 0 in future:
                flags.append('has_zero_in_future')
            if past and future and abs(fmean(future) - fmean(past)) > 2 * max(pstdev(past), abs(fmean(past)) * .1, 1e-12):
                flags.append('future_shift_warning')
            row.update(has_future=any(axis_epoch(t, kind) is not None and forecast[0] <= axis_epoch(t, kind) <= forecast[-1]
                                      for t, _ in records), flags=flags)
            result['covariates'].append(row)
    for _, _, _, summary, row in sorted(event_previews, key=lambda p: p[:4])[:5]:
        row['summaries'].append(summary)
    # Background previews have lower priority than the selected nearby events.
    for row in reversed(result['background']):
        overflow = len(canonical(result)) - char_budget
        if overflow > 0:
            row['truncated'] = True
            while row['text'] and len(canonical(result)) > char_budget:
                excess = len(canonical(result)) - char_budget
                row['text'] = row['text'][:-max(1, excess)]
    for row in reversed(result['events']):
        while row['summaries'] and len(canonical(result)) > char_budget:
            row['summaries'].pop()
    require(len(canonical(result)) <= char_budget, 'char_budget_below_catalog_metadata_size')
    return result


PROTOCOL_VERSION = 'v7.1.1-strongwarn-mmd'
LEAN_TOOL_NAMES = ('read_history', 'read_context', 'analyze_series', 'analyze_context',
                   'simulate_forecast', 'commit_forecast', 'retrieve_cases',
                   'query_reasoning_experience', 'query_agentic_experience')


def build_protocol_manifest(tool_profile, active_tool_names, system_prompt, tool_schemas, *, inline_verify):
    return copy.deepcopy(dict(protocol_version=PROTOCOL_VERSION, tool_profile=tool_profile,
        active_tool_names=list(active_tool_names), system_prompt=system_prompt,
        tool_schemas=tool_schemas, inline_verify=inline_verify))


def protocol_digest(tool_profile, active_tool_names, system_prompt, tool_schemas, *, inline_verify):
    return digest(build_protocol_manifest(tool_profile, active_tool_names, system_prompt,
                                         tool_schemas, inline_verify=inline_verify))
