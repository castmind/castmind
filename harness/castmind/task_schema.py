"""Dataset-independent task contract and prior-model projection."""
import copy
import math
import re

from castmind.context_tools import align_context_to_window, context_category, extract_numeric_series, axis_epoch


def _normalize_timestamp(value):
    if not isinstance(value, str):
        return value
    s = value.strip()
    if re.fullmatch(r'\d{4}-\d{2}', s):
        return f'{s}-01T00:00:00Z'
    if re.fullmatch(r'\d{4}', s):
        return f'{s}-01-01T00:00:00Z'
    return value

CANONICAL_DOMAINS = (
    'general', 'power_load', 'energy_price', 'renewable_energy', 'weather',
    'traffic_flow', 'healthcare', 'retail_sales', 'cloud_ops', 'finance',
    'macro_economy', 'supply_chain',
)


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def validate_task(task):
    """Raise ValueError for an invalid standard task, including masked bad values."""
    def check(condition, message):
        if not condition:
            raise ValueError(message)

    check(isinstance(task, dict), 'task must be a dict')
    for key in ('sample_id', 'dataset', 'domain', 'entity_id'):
        check(isinstance(task.get(key), str), f'{key} must be a string')
    axis = task.get('axis')
    check(isinstance(axis, dict), 'axis must be a dict')
    check(axis.get('kind') in ('timestamp', 'index'), 'invalid axis kind')
    for window in ('history', 'forecast'):
        check(isinstance(axis.get(window), list) and bool(axis[window]), f'axis.{window} must be non-empty')
    history = task.get('history')
    check(isinstance(history, dict), 'history must be a dict')
    values = history.get('values')
    check(isinstance(values, list) and len(values) == len(axis['history']), 'history length mismatch')
    check(not any(isinstance(v, bool) for v in values), 'boolean_history_value')
    check(all(v is None or _finite(v) for v in values), 'history values must be finite or None')
    if 'observed_mask' in history:
        mask = history['observed_mask']
        check(isinstance(mask, list) and len(mask) == len(values)
              and all(type(v) is bool for v in mask), 'invalid observed_mask')
    for key in ('history', 'forecast'):
        section = task.get(key)
        check(isinstance(section, dict), f'{key} must be a dict')
        for field in ('name', 'unit'):
            check(isinstance(section.get(field), str), f'{key}.{field} must be a string')
    check(isinstance(task.get('contexts'), list), 'contexts must be a list')
    origin = task.get('origin_time')
    if origin is None:
        origin = axis.get('origin_time')
    if origin is None:
        origin = axis['forecast'][0]
    origin_ep = axis_epoch(origin, axis['kind'])
    for item in task['contexts']:
        check(isinstance(item, dict), 'context must be a dict')
        for field in ('name', 'kind', 'visibility', 'unit'):
            check(isinstance(item.get(field), str), f'context.{field} must be a string')
        check('available_at' in item and 'value' in item and 'timestamps' in item,
              'context fields missing')
        check(item['timestamps'] is None or isinstance(item['timestamps'], list),
              'context.timestamps must be a list or None')
        if origin_ep is not None and item['visibility'] != 'known_future':
            records = [item] + (item['value'] if isinstance(item['value'], list) else [])
            for record in records:
                if isinstance(record, dict):
                    available = axis_epoch(record.get('available_at'), axis['kind'])
                    check(available is None or available <= origin_ep, 'future_context_leakage')
        if isinstance(item['value'], list) and item['timestamps'] is not None:
            check(len(item['value']) == len(item['timestamps']), 'context length mismatch')


def normalize_task(raw_task):
    """Copy a task, preserve adapter metadata, fill defaults, and validate it."""
    if not isinstance(raw_task, dict):
        raise ValueError('task must be a dict')
    task = copy.deepcopy(raw_task)
    for key, default in (('sample_id', ''), ('dataset', 'unknown'),
                         ('domain', 'general'), ('entity_id', '')):
        task[key] = str(task[key]) if task.get(key) is not None else default
    history = task.setdefault('history', {})
    if not isinstance(history, dict):
        raise ValueError('history must be a dict')
    for key in ('name', 'unit'):
        if history.get(key) is None:
            history[key] = ''
    if 'observed_mask' in history and history['observed_mask'] is None:
        del history['observed_mask']
    forecast = task.setdefault('forecast', {})
    if not isinstance(forecast, dict):
        raise ValueError('forecast must be a dict')
    for key in ('name', 'unit'):
        if forecast.get(key) is None:
            forecast[key] = history[key]
    task.setdefault('contexts', [])
    if not isinstance(task['contexts'], list):
        raise ValueError('contexts must be a list')
    for item in task['contexts']:
        if not isinstance(item, dict):
            raise ValueError('context must be a dict')
        for key, default in (('name', ''), ('kind', 'covariate'),
                             ('visibility', 'observed'), ('available_at', None),
                             ('timestamps', None), ('value', None), ('unit', '')):
            if key in ('name', 'kind', 'visibility', 'unit'):
                if item.get(key) is None:
                    item[key] = default
            else:
                item.setdefault(key, default)
    axis = task.get('axis')
    if isinstance(axis, dict) and axis.get('kind') == 'timestamp':
        for window in ('history', 'forecast'):
            if isinstance(axis.get(window), list):
                axis[window] = [_normalize_timestamp(t) for t in axis[window]]
        if 'origin_time' in axis:
            axis['origin_time'] = _normalize_timestamp(axis['origin_time'])
        if 'origin_time' in task:
            task['origin_time'] = _normalize_timestamp(task['origin_time'])
        for item in task['contexts']:
            item['available_at'] = _normalize_timestamp(item.get('available_at'))
            if isinstance(item.get('timestamps'), list):
                item['timestamps'] = [_normalize_timestamp(t) for t in item['timestamps']]
            if isinstance(item.get('value'), list):
                for rec in item['value']:
                    if isinstance(rec, dict) and 'timestamp' in rec:
                        rec['timestamp'] = _normalize_timestamp(rec['timestamp'])
    validate_task(task)
    return task


def project_for_prior(task, *, include_covariates=True):
    """Project only aligned, available numeric covariates into model inputs."""
    task = normalize_task(task)
    values = task['history']['values']
    mask = task['history'].get('observed_mask') or [True] * len(values)
    history = [float(v) if observed and v is not None else None
               for v, observed in zip(values, mask)]
    horizon = len(task['axis']['forecast'])
    past, future, ingested = {}, {}, []
    if include_covariates:
        for cid, item in enumerate(task['contexts']):
            if context_category(item) != 'covariate' or extract_numeric_series(item) is None:
                continue
            key = f'c{cid}'
            aligned = align_context_to_window(task, item, 'history')['values']
            if any(v is not None and _finite(v) for v in aligned):
                past[key] = aligned
                ingested.append(cid)
            if key in past and item['visibility'] in ('known_future', 'scenario'):
                aligned = align_context_to_window(task, item, 'forecast')['values']
                if any(v is not None and _finite(v) for v in aligned):
                    future[key] = aligned
    return dict(history=history, horizon=horizon, indices=list(range(horizon)),
                past=past, future=future, ingested_ids=ingested)
