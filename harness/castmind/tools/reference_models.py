"""Validated reference-only forecasts registered in a sample's workbench."""
import copy
from statistics import fmean

from castmind.context_tools import axis_epoch, context_category, extract_numeric_series
from castmind.history_tools import observed_history, same_cycle_baseline
from castmind.schema_codec import finite, require, validate
from castmind.contract import frozen_tool_schemas
from castmind.prior_anchor import AnchorResult
from .analysis_tools import _finite_series, _spectrum


def _seasonal_naive(task):
    values, series = _finite_series(task)
    periods = _spectrum(series)
    period = max(2, round(periods[0]['period'])) if periods else 1
    cycle = same_cycle_baseline(task)
    primary = cycle.get('weekly_slot_per_step', cycle['per_forecast_step'])
    daily = cycle['per_forecast_step']
    last = next(v for v in reversed(values) if v is not None)
    result = []
    for i in range(len(task['axis']['forecast'])):
        slot = primary[i] or daily[i]
        fallback = values[len(values) - period + i % period]
        result.append(slot['median'] if slot and finite(slot.get('median')) else
                      fallback if fallback is not None else last)
    return result


def _ets(task):
    values = observed_history(task)
    points = [(i, v) for i, v in enumerate(values) if v is not None]
    require(bool(points), 'no observed history values')
    level = points[0][1]
    trend = (points[1][1] - level) / (points[1][0] - points[0][0]) if len(points) > 1 else 0.
    alpha, beta, damping = .3, .1, .98
    for value in values[points[0][0] + 1:]:
        previous = level
        projected = level + damping * trend
        if value is None:
            level, trend = projected, damping * trend
        else:
            level = alpha * value + (1 - alpha) * projected
            trend = beta * (level - previous) + (1 - beta) * damping * trend
    forecasts = []
    for _ in task['axis']['forecast']:
        trend *= damping
        level += trend
        forecasts.append(level)
    return forecasts


def _whatif_task(task, overrides):
    require(bool(overrides), 'chronos3_whatif_requires_covariate_overrides')
    modified = copy.deepcopy(task)
    horizon = len(task['axis']['forecast'])
    kind = task['axis']['kind']
    steps = {axis_epoch(t, kind): i for i, t in enumerate(task['axis']['forecast'])}
    for override in overrides:
        cid = override['context_id']
        require(0 <= cid < len(modified.get('contexts', [])), 'context_id_out_of_bounds')
        fields = set(override) - {'context_id'}
        require(fields == {'scale'} or fields == {'start_step', 'end_step', 'value'},
                'override_requires_scale_or_value_interval')
        start, end = override.get('start_step', 0), override.get('end_step', horizon - 1)
        require(0 <= start <= end < horizon, 'override_interval_out_of_bounds')
        item = modified['contexts'][cid]
        numeric = extract_numeric_series(item)
        require(context_category(item) == 'covariate' and numeric is not None,
                'override_requires_numeric_covariate')
        times, values = numeric
        raw = item['value']['values'] if isinstance(item['value'], dict) else item['value']
        matches = 0
        for j, (timestamp, value) in enumerate(zip(times, values, strict=True)):
            step = steps.get(axis_epoch(timestamp, kind))
            if step is not None and start <= step <= end and value is not None:
                replacement = value * override['scale'] if 'scale' in override else override['value']
                require(finite(replacement), 'override_requires_finite_value')
                raw[j] = replacement
                matches += 1
        require(matches > 0, 'override_has_no_forecast_numeric_values')
    return modified


def _prediction(raw):
    if isinstance(raw, AnchorResult):
        return raw.values, raw.provenance
    if isinstance(raw, dict):
        return raw['values'], raw.get('provenance', {})
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return raw
    return raw, {}


def make_run_reference_forecaster_tool(task, workbench, *, predictor_fn=None,
                                       anchor_runner=None, max_calls=2):
    require(type(max_calls) is int and max_calls >= 0, 'invalid_reference_forecaster_max_calls')
    schema = frozen_tool_schemas(['run_reference_forecaster'])[0]['function']['parameters']
    # Keep the sample budget on its workbench so recreating a tool cannot reset it.
    if not hasattr(workbench, '_reference_forecaster_calls'):
        workbench._reference_forecaster_calls = 0

    def run_reference_forecaster(args):
        validate(args, schema)
        require(workbench._reference_forecaster_calls < max_calls, 'reference_forecaster_call_limit_exceeded')
        model = args['model']
        require(model == 'chronos3_whatif' or 'covariate_overrides' not in args,
                'covariate_overrides_require_chronos3_whatif')
        modified = _whatif_task(task, args.get('covariate_overrides')) if model == 'chronos3_whatif' else None
        if model == 'chronos3_whatif':
            require(predictor_fn is not None or anchor_runner is not None, 'chronos3_whatif_requires_predictor')
        elif model in ('t0', 'granite', 'timestral', 'chronos2') and predictor_fn is None:
            raise ValueError('reference_predictor_fn_required')
        # Count dispatched attempts, including backend failures, to bound model cost.
        workbench._reference_forecaster_calls += 1
        if model == 'seasonal_naive':
            raw = _seasonal_naive(task)
        elif model == 'ets':
            raw = _ets(task)
        elif model == 'chronos3_whatif':
            raw = predictor_fn(modified, model) if predictor_fn is not None else anchor_runner.run(modified)
        else:
            raw = predictor_fn(copy.deepcopy(task), model)
        values, provenance = _prediction(raw)
        provenance = dict(copy.deepcopy(provenance), reference_model=model)
        if modified is not None:
            provenance['covariate_overrides'] = copy.deepcopy(args['covariate_overrides'])
        registered = workbench.register_reference(model, values, provenance, args['reason'])
        return dict(registered, model=model, remaining_calls=max_calls - workbench._reference_forecaster_calls)

    return run_reference_forecaster
