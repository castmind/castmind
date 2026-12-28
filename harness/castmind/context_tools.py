"""Three-category context catalog, enhanced statistical analysis, alignment, and raw reading tools ."""
from collections import Counter, defaultdict
import math
from statistics import fmean, median, pstdev

from castmind.history_tools import (
    PAGE_CHAR_LIMIT,
    _r,
    axis_label,
    observed_history,
    parse_instant,
    same_cycle_baseline,
    step_seconds,
)
from castmind.schema_codec import (
    array,
    canonical,
    enum,
    finite,
    integer,
    number,
    obj,
    require,
    string,
    tool,
)

EVENT_KINDS = {'event', 'action', 'reservation', 'intention'}
BACKGROUND_KINDS = {'static', 'text'}

CONTEXT_GUIDE = (
    'Delivered context is organized into 3 categories—do not inspect everything; read or analyze only what matters:\n'
    '1. covariate: Time-indexed numeric or structured variables (weather, load, plans, calendar). '
    'Use analyze_context (screen/continuous/categorical) for historical relationships and inspect_context_support to align future values with Y0.\n'
    '2. event: Discrete events, actions, or reservations (meals, interventions, bookings). '
    'Use analyze_context (event_response) for historical post-event target shifts and read_context for raw details. '
    'CRITICAL for kind="reservation"/"intention" (role="partial_demand_floor"): reservations represent a PARTIAL SUBSET / LOWER-BOUND FLOOR '
    'of total demand, NEVER an additive increment on top of Y0. When reservation count R_t <= Y0_t, normal Y0 ALREADY includes typical '
    'bookings plus walk-in/on-demand usage—do NOT add R_t or delta(R_t) onto Y0 unless historical statistics prove a strong positive '
    'response on non-flat target data; only lift Y0 reliably when R_t exceeds Y0_t (floor violation) or is an extreme outlier backed by history.\n'
    '3. background: Static profiles, narrative text, or conditional future scenarios. Use read_context on demand.'
)


def availability_grade(item):
    if item['visibility'] == 'scenario':
        return 'hypothetical'
    if item['kind'] == 'calendar':
        return 'derived_calendar'
    return 'declared_by_origin' if item['available_at'] is not None else 'availability_unverified'


def extract_numeric_series(item):
    """Return (timestamps, values) if item represents a 1D numeric series, else None."""
    value, times = item['value'], item['timestamps']
    mask = None
    if isinstance(value, dict) and {'timestamps', 'values'} <= value.keys():
        times, value = value['timestamps'], value['values']
        mask = value_mask = item['value'].get('observed_mask')
    if (
        isinstance(times, list)
        and isinstance(value, list)
        and len(times) == len(value)
        and all(p is None or finite(p) for p in value)
    ):
        if mask is not None and len(mask) == len(value):
            cleaned = [float(v) if (m and v is not None) else None for v, m in zip(value, mask, strict=True)]
        else:
            cleaned = [float(v) if v is not None else None for v in value]
        return times, cleaned
    return None


def record_timestamp(record):
    if isinstance(record, dict):
        for key in ('timestamp', 'time', 'event_time', 'visit_time'):
            if key in record and record[key] is not None:
                return record[key]
    return None


def extract_records(item):
    """Extract [(timestamp_or_None, value), ...] from series, list, or timestamped dict."""
    num = extract_numeric_series(item)
    if num is not None:
        return list(zip(num[0], num[1], strict=True))
    value, times = item['value'], item['timestamps']
    if isinstance(value, list):
        if times is not None and len(times) == len(value):
            return list(zip(times, value, strict=True))
        return [(record_timestamp(r), r) for r in value]
    if isinstance(value, dict):
        return [(record_timestamp(value), value)]
    return []


def context_category(item):
    """Map any delivered context to one of the 3 canonical categories."""
    if item['kind'] in EVENT_KINDS:
        return 'event'
    if item['kind'] in BACKGROUND_KINDS:
        return 'background'
    if extract_numeric_series(item) is not None:
        return 'covariate'
    if isinstance(item['value'], list) and item['value'] and isinstance(item['value'][0], dict):
        if record_timestamp(item['value'][0]) is not None or item['timestamps'] is not None:
            return 'covariate'
    return 'background'


def axis_epoch(value, kind):
    if kind == 'timestamp':
        dt = parse_instant(value)
        return dt.timestamp() if dt is not None else None
    return float(value) if type(value) in (int, float) else None


def _grid_epochs(task, window):
    kind = task['axis']['kind']
    return [axis_epoch(t, kind) for t in task['axis'][window]]


def snap_index(epoch, grid_epochs, tolerance):
    """Map an instant to the exact or nearest grid index within tolerance (<= 1 step).

    Returns (index, offset_seconds) or (None, None).
    """
    if epoch is None or not grid_epochs:
        return None, None
    # Binary search since grid is strictly increasing
    lo, hi = 0, len(grid_epochs) - 1
    if epoch < grid_epochs[0] - tolerance or epoch > grid_epochs[-1] + tolerance:
        return None, None
    while lo < hi:
        mid = (lo + hi) // 2
        if grid_epochs[mid] < epoch:
            lo = mid + 1
        else:
            hi = mid
    best_i = lo
    best_diff = epoch - grid_epochs[lo]
    if lo > 0:
        prev_diff = epoch - grid_epochs[lo - 1]
        if abs(prev_diff) <= abs(best_diff):
            best_i = lo - 1
            best_diff = prev_diff
    if abs(best_diff) <= tolerance:
        return best_i, best_diff
    return None, None


def _tolerance(task):
    if task['axis']['kind'] == 'timestamp':
        step = step_seconds(task)
        return step * 0.51 if step else 0.0
    return 0.0


def align_context_to_window(task, item, window, *, field=None, allow_snap=True):
    """Align a context item onto history or forecast axis.

    Returns dict(values=[...], matched=int, snapped=int, max_snap_sec=float, eligible=bool, fields=[...]).
    """
    kind = task['axis']['kind']
    grid = _grid_epochs(task, window)
    n = len(grid)
    vis = item['visibility']
    # Calendar is derived from timestamps and always safe for alignment; other future items require known_future + available_at
    eligible = (
        vis in ('history_only', 'known_future')
        and (
            window == 'history'
            or vis == 'known_future'
            and (item['available_at'] is not None or item['kind'] == 'calendar')
        )
    )
    if not eligible:
        return dict(values=[None] * n, matched=0, snapped=0, max_snap_sec=0.0, eligible=False, fields=[])

    records = extract_records(item)
    tol = _tolerance(task) if allow_snap else 0.0
    buckets = defaultdict(list)
    snap_offsets = []
    discovered_fields = set()

    for t, val in records:
        if isinstance(val, dict):
            discovered_fields.update(k for k in val.keys() if k not in ('timestamp', 'time', 'event_time', 'visit_time'))
        ep = axis_epoch(t, kind)
        if ep is None:
            continue
        idx, diff = snap_index(ep, grid, tol)
        if idx is not None:
            buckets[idx].append((abs(diff), diff, val))

    aligned = [None] * n
    matched = 0
    snapped = 0
    for idx, candidates in buckets.items():
        # Pick the closest record to the grid point
        candidates.sort(key=lambda x: x[0])
        abs_d, raw_d, val = candidates[0]
        if field is not None:
            val = val.get(field) if isinstance(val, dict) else None
        elif isinstance(val, dict):
            # Row already carries the aligned grid timestamp; drop redundant time keys to keep pages compact.
            val = {k: v for k, v in val.items() if k not in ('timestamp', 'time', 'event_time', 'visit_time')}
        if val is not None:
            aligned[idx] = val
            matched += 1
            if abs_d > 1e-6:
                snapped += 1
                snap_offsets.append(abs_d)

    return dict(
        values=aligned,
        matched=matched,
        snapped=snapped,
        max_snap_sec=_r(max(snap_offsets), 1) if snap_offsets else 0.0,
        eligible=True,
        fields=sorted(discovered_fields),
    )


def _preview_context(task, item, cid):
    """Build compact, leak-free catalog entry with distribution preview."""
    cat = context_category(item)
    entry = dict(
        id=cid,
        category=cat,
        name=item['name'],
        kind=item['kind'],
        unit=item['unit'],
        visibility=item['visibility'],
        availability=availability_grade(item),
    )
    if item.get('description'):
        entry['description'] = item['description'][:140]
    if item['kind'] in ('reservation', 'intention'):
        entry['role'] = 'partial_demand_floor'

    num = extract_numeric_series(item)
    if num is not None:
        h_al = align_context_to_window(task, item, 'history')
        h_obs = [v for v in h_al['values'] if finite(v)]
        entry['subtype'] = 'numeric_series'
        entry['rows'] = len(num[0])
        if h_obs:
            entry['hist_range'] = [_r(min(h_obs)), _r(median(h_obs)), _r(max(h_obs))]
        if item['visibility'] == 'known_future':
            f_al = align_context_to_window(task, item, 'forecast')
            f_obs = [v for v in f_al['values'] if finite(v)]
            if f_obs:
                entry['future_range'] = [_r(min(f_obs)), _r(median(f_obs)), _r(max(f_obs))]
                if len(h_obs) > 1:
                    sd = pstdev(h_obs)
                    if sd > 1e-12:
                        entry['future_shift_z'] = _r((fmean(f_obs) - fmean(h_obs)) / sd, 2)
        return entry

    if cat == 'covariate' and isinstance(item['value'], list) and item['value'] and isinstance(item['value'][0], dict):
        recs = item['value']
        fields = [k for k in recs[0].keys() if k not in ('timestamp', 'time', 'event_time', 'visit_time')]
        entry['subtype'] = 'structured_series'
        entry['rows'] = len(recs)
        entry['fields'] = fields
        # Compact value distribution preview for low-cardinality fields (e.g. open, promo, holiday)
        preview = {}
        for f in fields[:6]:
            vals = [r.get(f) for r in recs if r.get(f) is not None]
            if not vals:
                continue
            if all(type(v) in (str, bool, int) for v in vals):
                cnt = Counter(vals)
                if len(cnt) <= 8:
                    preview[f] = {str(k): n for k, n in sorted(cnt.items(), key=lambda x: -x[1])}
                else:
                    preview[f] = f'{len(cnt)} distinct values'
            elif all(finite(v) for v in vals):
                preview[f] = dict(min=_r(min(vals)), max=_r(max(vals)))
        if preview:
            entry['value_preview'] = preview
        return entry

    if cat == 'event':
        recs = extract_records(item)
        entry['records'] = len(recs)
        if isinstance(item['value'], dict):
            entry['subtype'] = 'origin_event'
            entry['fields'] = sorted(item['value'].keys())
            # Tiny origin event summary (e.g., CGMacros meal_event has 6 scalar fields)
            if len(canonical(item['value'])) <= 240:
                entry['preview'] = item['value']
        elif recs:
            entry['subtype'] = 'event_stream'
            if isinstance(recs[0][1], dict):
                entry['fields'] = sorted(k for k in recs[0][1].keys() if k not in ('timestamp', 'time', 'event_time', 'visit_time'))
            ts_list = [t for t, _ in recs if t is not None]
            if ts_list:
                entry['time_span'] = [ts_list[0], ts_list[-1]]
        return entry

    # background
    raw = item['value']
    if isinstance(raw, dict):
        entry['subtype'] = 'profile_dict'
        entry['fields'] = sorted(raw.keys())[:16]
        if len(raw) > 16:
            entry['total_fields'] = len(raw)
    elif isinstance(raw, str):
        entry['subtype'] = 'text'
        entry['chars'] = len(raw)
    elif isinstance(raw, list):
        entry['subtype'] = 'list'
        entry['items'] = len(raw)
    return entry


def enriched_catalog(task):
    return [_preview_context(task, item, i) for i, item in enumerate(task['contexts'])]


def annotate_catalog_ingestion(task, catalog, actual_model, past_keys, future_keys):
    """Tag each catalog item with whether Y0's foundation backend already ingested it.

    Returns (annotated_catalog, y0_context_coverage).
    """
    past_set = set(past_keys) if actual_model != 'granite' else set()
    future_set = set(future_keys) if actual_model != 'granite' else set()

    def _matches(keys, name):
        prefix = 'context:' + name
        return any(k == prefix or k.startswith(prefix + '.') for k in keys)

    annotated = []
    ingested_past_ids = []
    ingested_future_ids = []
    unmodeled_known_future_ids = []
    unmodeled_event_or_bg_ids = []

    for entry, item in zip(catalog, task['contexts'], strict=True):
        out = dict(entry)
        name = item['name']
        in_future = _matches(future_set, name)
        in_past = _matches(past_set, name)
        if in_future:
            status = 'past_and_future'
            ingested_future_ids.append(entry['id'])
            ingested_past_ids.append(entry['id'])
        elif in_past:
            status = 'past_only'
            ingested_past_ids.append(entry['id'])
        else:
            status = 'not_ingested'
            if item['visibility'] == 'known_future':
                unmodeled_known_future_ids.append(entry['id'])
            elif entry['category'] in ('event', 'background') or item['visibility'] in ('scenario', 'static'):
                unmodeled_event_or_bg_ids.append(entry['id'])
        out['ingested_by_y0'] = status
        annotated.append(out)

    coverage = dict(
        actual_model=actual_model,
        ingested_past_count=len(ingested_past_ids),
        ingested_future_count=len(ingested_future_ids),
        unmodeled_known_future_ids=unmodeled_known_future_ids,
        unmodeled_event_or_bg_ids=unmodeled_event_or_bg_ids,
        all_contexts_already_ingested=(
            bool(annotated)
            and not unmodeled_known_future_ids
            and not unmodeled_event_or_bg_ids
            and len(ingested_past_ids) == len(annotated)
        ),
    )
    return annotated, coverage


def _pearson(xs, ys):
    if len(xs) < 4:
        return None
    mx, my = fmean(xs), fmean(ys)
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True)) / math.sqrt(vx * vy)


def _lagged_corr(cov_vals, target_vals, lag):
    """Correlation between cov[t - lag] and target[t] (lag >= 0 means cov leads target)."""
    pairs = [
        (cov_vals[t - lag], target_vals[t])
        for t in range(lag, len(target_vals))
        if finite(cov_vals[t - lag]) and target_vals[t] is not None
    ]
    if len(pairs) < 4:
        return None, len(pairs)
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    return _pearson(xs, ys), len(pairs)


def _group_stats(vals):
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    p25 = s[int(0.25 * (n - 1))]
    p75 = s[int(0.75 * (n - 1))]
    return dict(
        count=n,
        mean=_r(fmean(s)),
        median=_r(median(s)),
        std=_r(pstdev(s) if n > 1 else 0.0),
        p25=_r(p25),
        p75=_r(p75),
        zero_rate=_r(sum(abs(v) <= 1e-9 for v in s) / n, 3),
    )


def _extract_numeric_history_series(task, item, field=None):
    """Align numeric series (or numeric field inside structured list[dict]) to target history."""
    al = align_context_to_window(task, item, 'history', field=field, allow_snap=True)
    if not al['eligible']:
        return None, al
    vals = [float(v) if finite(v) else None for v in al['values']]
    return vals, al


def analyze_context(task, args):
    """General-purpose statistical analysis of context vs historical target (never prescribes edits)."""
    mode = args['mode']
    items = task['contexts']
    target = observed_history(task)
    n_hist = len(target)

    if mode == 'screen':
        ids = args.get('ids')
        if ids is None and args.get('id') is not None:
            ids = [args['id']]
        if ids is None:
            ids = [i for i, it in enumerate(items) if extract_numeric_series(it) is not None]
        require(all(0 <= i < len(items) for i in ids), 'context id out of bounds')
        rankings = []
        for cid in ids:
            item = items[cid]
            cov_h, al = _extract_numeric_history_series(task, item, args.get('field'))
            if cov_h is None:
                continue
            r0, n0 = _lagged_corr(cov_h, target, 0)
            best_lag, best_r = 0, r0
            for lag in (1, 2, 3, 6, 12, 24):
                if lag < n_hist - 4:
                    rl, _ = _lagged_corr(cov_h, target, lag)
                    if rl is not None and (best_r is None or abs(rl) > abs(best_r)):
                        best_lag, best_r = lag, rl
            if best_r is None:
                continue
            entry = dict(
                id=cid,
                name=item['name'],
                visibility=item['visibility'],
                matched_points=n0,
                corr_lag0=_r(r0, 3),
                best_lag=best_lag,
                best_corr=_r(best_r, 3),
            )
            if item['visibility'] == 'known_future':
                f_al = align_context_to_window(task, item, 'forecast', field=args.get('field'))
                f_obs = [float(v) for v in f_al['values'] if finite(v)]
                h_obs = [v for v in cov_h if v is not None]
                if f_obs and len(h_obs) > 1 and pstdev(h_obs) > 1e-12:
                    entry['future_shift_z'] = _r((fmean(f_obs) - fmean(h_obs)) / pstdev(h_obs), 2)
            rankings.append(entry)
        rankings.sort(key=lambda x: -abs(x['best_corr']))
        top_k = min(args.get('top_k', 8), 16)
        return dict(
            mode='screen',
            screened_count=len(ids),
            ranked_top=rankings[:top_k],
            note='Historical correlations only (cov leads target by lag steps). Correlation does not guarantee causation.',
        )

    cid = args.get('id')
    if cid is None and isinstance(args.get('ids'), list) and len(args['ids']) == 1:
        cid = args['ids'][0]
    require(cid is not None and 0 <= cid < len(items), 'valid context id required')
    item = items[cid]
    field = args.get('field')

    if mode == 'continuous':
        cov_h, al = _extract_numeric_history_series(task, item, field)
        require(cov_h is not None, 'selected context is not alignable as a numeric series')
        lag_profile = {}
        for lag in (0, 1, 2, 3, 6, 12, 24):
            if lag < n_hist - 4:
                r, cnt = _lagged_corr(cov_h, target, lag)
                if r is not None:
                    lag_profile[f'lag_{lag}'] = dict(corr=_r(r, 3), count=cnt)
        # Quartile bins of contemporaneous covariate -> target distribution
        pairs = [(x, y) for x, y in zip(cov_h, target, strict=True) if x is not None and y is not None]
        bins = []
        if len(pairs) >= 8:
            xs_sorted = sorted(x for x, _ in pairs)
            q_edges = [
                xs_sorted[0],
                xs_sorted[len(xs_sorted) // 4],
                xs_sorted[len(xs_sorted) // 2],
                xs_sorted[(3 * len(xs_sorted)) // 4],
                xs_sorted[-1],
            ]
            # Deduplicate edges if variable is discrete/stepped
            uniq_edges = []
            for e in q_edges:
                if not uniq_edges or e > uniq_edges[-1]:
                    uniq_edges.append(e)
            for b_i in range(len(uniq_edges) - 1):
                lo_e, hi_e = uniq_edges[b_i], uniq_edges[b_i + 1]
                ys_bin = [
                    y for x, y in pairs
                    if (lo_e <= x <= hi_e if b_i == len(uniq_edges) - 2 else lo_e <= x < hi_e)
                ]
                if ys_bin:
                    bins.append(dict(cov_range=[_r(lo_e), _r(hi_e)], target=_group_stats(ys_bin)))
        future_summary = None
        if item['visibility'] == 'known_future':
            f_al = align_context_to_window(task, item, 'forecast', field=field)
            f_obs = [float(v) for v in f_al['values'] if finite(v)]
            if f_obs:
                future_summary = dict(
                    count=len(f_obs),
                    min=_r(min(f_obs)),
                    median=_r(median(f_obs)),
                    max=_r(max(f_obs)),
                )
        return dict(
            mode='continuous',
            id=cid,
            name=item['name'],
            field=field,
            unit=item['unit'],
            matched_history_points=len(pairs),
            snapped_points=al['snapped'],
            max_snap_seconds=al['max_snap_sec'],
            lag_correlations=lag_profile,
            quantile_bin_target_stats=bins,
            future_summary=future_summary,
            note='Historical statistical association only; no causal coefficient assumed.',
        )

    if mode == 'categorical':
        # If structured dict list and field omitted, pick the first non-timestamp field or report available fields
        if field is None and isinstance(item['value'], list) and item['value'] and isinstance(item['value'][0], dict):
            avail_fields = [k for k in item['value'][0].keys() if k not in ('timestamp', 'time', 'event_time', 'visit_time')]
            if len(avail_fields) == 1:
                field = avail_fields[0]
            else:
                require(False, f'specify field for structured context {item["name"]}: {avail_fields}')

        h_al = align_context_to_window(task, item, 'history', field=field, allow_snap=True)
        groups = defaultdict(list)
        for x, y in zip(h_al['values'], target, strict=True):
            if x is not None and y is not None:
                key = str(x)
                groups[key].append(y)
        hist_stats = {
            k: _group_stats(ys)
            for k, ys in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:12]
        }

        # Also inspect future state counts & positions if known_future
        future_states = {}
        calendar_reference = None
        if item['visibility'] == 'known_future':
            f_al = align_context_to_window(task, item, 'forecast', field=field, allow_snap=True)
            by_state_idx = defaultdict(list)
            for idx, v in enumerate(f_al['values']):
                if v is not None:
                    by_state_idx[str(v)].append(idx)
            future_states = {
                k: dict(count=len(idxs), forecast_indices=idxs[:32])
                for k, idxs in sorted(by_state_idx.items(), key=lambda kv: -len(kv[1]))[:12]
            }
            # If the plan only exists in the forecast window (e.g. Rossmann retail_plan),
            # provide transparent native-axis historical cycle baseline for each future state's dates!
            if not hist_stats and by_state_idx:
                cycle = same_cycle_baseline(task)
                if cycle['mode'] in ('same_weekday', 'same_clock_time'):
                    ref = {}
                    for k, idxs in by_state_idx.items():
                        matched_cycle = [cycle['per_forecast_step'][i] for i in idxs if cycle['per_forecast_step'][i] is not None]
                        if matched_cycle:
                            meds = [m['median'] for m in matched_cycle if m.get('median') is not None]
                            zrates = [m['zero_rate'] for m in matched_cycle if m.get('zero_rate') is not None]
                            ref[k] = dict(
                                baseline_mode=cycle['mode'],
                                matched_forecast_steps=len(matched_cycle),
                                hist_cycle_median_avg=_r(fmean(meds)) if meds else None,
                                hist_cycle_zero_rate_avg=_r(fmean(zrates), 3) if zrates else None,
                            )
                    if ref:
                        calendar_reference = dict(
                            note='Context has no historical records; showing historical same-cycle baseline on matching forecast timestamps as secondary reference.',
                            by_future_state=ref,
                        )

        return dict(
            mode='categorical',
            id=cid,
            name=item['name'],
            field=field,
            historical_overlap=h_al['matched'],
            historical_state_stats=hist_stats,
            future_states=future_states,
            secondary_calendar_reference=calendar_reference,
            note='Descriptive state-grouped target statistics only.',
        )

    if mode == 'event_response':
        recs = extract_records(item)
        # Single origin-level event dict (e.g. an intervention or meal declared right at forecast_origin)
        if isinstance(item['value'], dict) and record_timestamp(item['value']) is None:
            obs_target = [v for v in target if v is not None]
            return dict(
                mode='event_response',
                id=cid,
                name=item['name'],
                event_scope='origin_time_declared_event',
                origin_event=item['value'],
                last_observed_target=_r(obs_target[-1]) if obs_target else None,
                note=(
                    'Explicit event declared at forecast_origin (single-event window; historical repeat curve is not applicable). '
                    'Do NOT dismiss this event solely because historical repeats are absent: assess its expected direction, '
                    'onset/peak lag, and magnitude using any static baseline profiles, recent target dynamics, and domain knowledge.'
                ),
            )

        kind = task['axis']['kind']
        h_grid = _grid_epochs(task, 'history')
        tol = _tolerance(task)
        pre_steps = min(args.get('pre_steps', 2), 6)
        post_steps = min(args.get('post_steps', 12), 24)
        filter_field = args.get('field')

        event_anchors = []
        for t, val in recs:
            # Optional filtering: if field specified on dict events, require positive / truthy value
            if filter_field is not None and isinstance(val, dict):
                fv = val.get(filter_field)
                if fv is None or (finite(fv) and fv <= 0) or (type(fv) is bool and not fv):
                    continue
            ep = axis_epoch(t, kind)
            idx, diff = snap_index(ep, h_grid, tol)
            if idx is not None and target[idx] is not None:
                event_anchors.append((idx, diff, t, val))

        if not event_anchors:
            return dict(
                mode='event_response',
                id=cid,
                name=item['name'],
                field=filter_field,
                historical_event_count=0,
                total_records=len(recs),
                note='No historical events matched the target history grid within 1 step tolerance.',
            )

        # Compute delta(tau) = target[idx + tau] - target[idx]
        lags = list(range(-pre_steps, post_steps + 1))
        deltas_by_lag = {tau: [] for tau in lags}
        for idx, _diff, _t, _val in event_anchors:
            base = target[idx]
            for tau in lags:
                j = idx + tau
                if 0 <= j < n_hist and target[j] is not None:
                    deltas_by_lag[tau].append(target[j] - base)

        curve = {}
        peak_lag, peak_med = None, None
        for tau in lags:
            ds = deltas_by_lag[tau]
            if not ds:
                continue
            med = median(ds)
            s = sorted(ds)
            curve[f't{tau:+d}'] = dict(
                n=len(ds),
                median_delta=_r(med),
                p25=_r(s[int(0.25 * (len(s) - 1))]),
                p75=_r(s[int(0.75 * (len(s) - 1))]),
                pos_rate=_r(sum(d > 0 for d in ds) / len(ds), 2),
                neg_rate=_r(sum(d < 0 for d in ds) / len(ds), 2),
            )
            if tau > 0 and (peak_med is None or abs(med) > abs(peak_med)):
                peak_lag, peak_med = tau, med

        # Recent events near forecast origin (last 4)
        recent = [
            dict(
                history_index=idx,
                steps_before_origin=n_hist - idx,
                snap_offset_sec=_r(diff, 1),
                timestamp=t,
                value=val,
            )
            for idx, diff, t, val in event_anchors[-4:]
        ]
        return dict(
            mode='event_response',
            id=cid,
            name=item['name'],
            field=filter_field,
            historical_event_count=len(event_anchors),
            max_snap_seconds=_r(max(abs(d) for _, d, _, _ in event_anchors), 1),
            peak_post_lag_steps=peak_lag,
            peak_median_delta=_r(peak_med),
            response_curve_vs_event_time=curve,
            recent_historical_events=recent,
            note='Observed target change relative to event-time level (delta = y[t+lag] - y[t]). Not a causal effect guarantee.',
        )

    raise ValueError(f'unknown analyze_context mode: {mode}')


def bounded_page(build, maximum):
    for count in range(maximum, 0, -1):
        page = build(count)
        if len(canonical(page)) <= PAGE_CHAR_LIMIT:
            return page
    raise ValueError('even one context record exceeds the page limit')


def inspect_context_support(task, args, y0, *, max_points=48, max_ids=4):
    """Align contexts alongside Y0; legacy limits remain 48 points and 4 IDs by default."""
    items = task['contexts']
    ids = args['ids']
    require(1 <= len(ids) <= max_ids and len(set(ids)) == len(ids) and all(0 <= i < len(items) for i in ids),
            f'choose 1 to {max_ids} distinct catalog IDs')
    window = args.get('window', 'forecast')
    axis = task['axis'][window]
    n = len(axis)
    start = args.get('start', 0 if window == 'forecast' else max(0, n - 32))
    require(0 <= start < n, f'start {start} outside {window} axis length {n}')
    max_count = min(args.get('count', 32), max_points, n - start)
    field = args.get('field')

    cols_meta = []
    cols_data = []
    for cid in ids:
        item = items[cid]
        al = align_context_to_window(task, item, window, field=field, allow_snap=True)
        values = al['values']
        sub_fields = None
        if field is None and al['fields'] and any(isinstance(v, dict) for v in values):
            sub_fields = al['fields']
            values = [
                [v.get(f) for f in sub_fields] if isinstance(v, dict) else None
                for v in values
            ]
        meta = dict(
            id=cid,
            name=item['name'],
            kind=item['kind'],
            unit=item['unit'],
            visibility=item['visibility'],
            field=field,
            eligible=al['eligible'],
            matched=al['matched'],
            snapped=al['snapped'],
        )
        if sub_fields is not None:
            meta['sub_fields'] = sub_fields
        cols_meta.append(meta)
        cols_data.append(values)

    cycle = same_cycle_baseline(task) if window == 'forecast' else None
    hist_target = observed_history(task) if window == 'history' else None

    def build(count):
        end = start + count
        labels = [axis_label(t, task['axis']['kind']) for t in axis[start:end]]
        rows = [[col[i] for col in cols_data] for i in range(start, end)]
        out = dict(
            window=window,
            start=start,
            total=n,
            next_start=end if end < n else None,
            timestamps=labels,
            columns=cols_meta,
            values=rows,
        )
        if window == 'forecast' and y0 is not None:
            out['y0'] = [_r(v) for v in y0[start:end]]
            if cycle and cycle['mode'] in ('same_clock_time', 'same_weekday'):
                slice_c = cycle['per_forecast_step'][start:end]
                base_out = dict(
                    mode=cycle['mode'],
                    medians=[x['median'] if x else None for x in slice_c],
                )
                w_steps = cycle.get('weekly_slot_per_step')
                if w_steps:
                    slice_w = w_steps[start:end]
                    base_out['weekly_slot_medians'] = [x['median'] if x else None for x in slice_w]
                    base_out['note'] = (
                        'medians mixes all weekdays; prefer weekly_slot_medians (exact same weekday+clock, timezone-invariant) '
                        'when judging whether Y0 fits day-of-week shape.'
                    )
                if cycle['mode'] == 'same_weekday':
                    base_out['weekdays'] = [x['weekday'] if x else None for x in slice_c]
                    base_out['zero_rates'] = [x['zero_rate'] if x else None for x in slice_c]
                out['hist_same_cycle_baseline'] = base_out
        elif window == 'history' and hist_target is not None:
            out['target_history'] = [_r(v) for v in hist_target[start:end]]
        return out

    return bounded_page(build, max_count)


def read_context(task, args, *, max_points=48):
    """Read raw context records (background/text/profile, events, or raw covariate slices) with dynamic paging."""
    items = task['contexts']
    cid = args['id']
    require(0 <= cid < len(items), 'context id out of bounds')
    item = items[cid]
    cat = context_category(item)
    window = args.get('window', 'forecast' if item['visibility'] == 'known_future' else 'all')
    offset = args.get('start', 0)

    # Numeric or structured time-indexed context with optional window slicing
    num = extract_numeric_series(item)
    if num is not None and window in ('history', 'forecast'):
        al = align_context_to_window(task, item, window, allow_snap=True)
        axis = task['axis'][window]
        n = len(axis)
        require(0 <= offset < n, 'start exceeds selected window')
        max_count = min(args.get('count', 32), max_points, n - offset)
        def build(count):
            end = offset + count
            return dict(
                id=cid, name=item['name'], category=cat, unit=item['unit'], window=window,
                start=offset, total=n, next_start=end if end < n else None,
                timestamps=[axis_label(t, task['axis']['kind']) for t in axis[offset:end]],
                values=[_r(v) for v in al['values'][offset:end]],
            )
        return bounded_page(build, max_count)

    raw = item['value']
    if isinstance(raw, list):
        n = len(raw)
        if n == 0:
            require(offset == 0, 'empty context list')
            return dict(id=cid, name=item['name'], category=cat, total=0, next_start=None, records=[])
        require(0 <= offset < n, f'start {offset} exceeds record count {n}')
        times = item['timestamps']
        max_count = min(args.get('count', 32), max_points, n - offset)
        def build(count):
            end = offset + count
            recs = raw[offset:end]
            if times is not None and len(times) == n:
                recs = [dict(timestamp=t, value=v) for t, v in zip(times[offset:end], recs, strict=True)]
            return dict(
                id=cid, name=item['name'], category=cat, kind=item['kind'], unit=item['unit'],
                visibility=item['visibility'], availability=availability_grade(item),
                start=offset, total=n, next_start=end if end < n else None, records=recs,
            )
        return bounded_page(build, max_count)

    if isinstance(raw, dict) and {'timestamps', 'values'} <= raw.keys():
        ts, vs = raw['timestamps'], raw['values']
        n = len(vs)
        require(0 <= offset < n, 'start exceeds series length')
        max_count = min(args.get('count', 32), max_points, n - offset)
        def build(count):
            end = offset + count
            meta = {k: v for k, v in raw.items() if k not in ('timestamps', 'values', 'observed_mask')}
            return dict(
                id=cid, name=item['name'], category=cat, unit=item['unit'],
                meta=meta, start=offset, total=n, next_start=end if end < n else None,
                timestamps=ts[offset:end], values=vs[offset:end],
            )
        return bounded_page(build, max_count)

    if isinstance(raw, str):
        n = len(raw)
        require(offset < n or (offset == 0 and n == 0), 'start exceeds text length')
        chunk = raw[offset:offset + 2400]
        end = offset + len(chunk)
        return dict(
            id=cid, name=item['name'], category=cat, visibility=item['visibility'],
            start=offset, total=n, next_start=end if end < n else None, value=chunk,
        )

    require(offset == 0, 'single-record context has no pages')
    return dict(
        id=cid, name=item['name'], category=cat, kind=item['kind'], unit=item['unit'],
        visibility=item['visibility'], availability=availability_grade(item), value=raw,
    )


def calculate(args):
    """Bounded scalar and batch vector arithmetic (no code execution)."""
    op = args['operation']
    vals = args['values']
    require(all(finite(v) for v in vals), 'all values must be finite numbers')
    if op == 'sum':
        res = sum(vals)
    elif op == 'mean':
        res = fmean(vals)
    elif op == 'median':
        res = median(vals)
    elif op == 'difference':
        require(len(vals) == 2, 'difference requires exactly 2 values')
        res = vals[0] - vals[1]
    elif op == 'ratio':
        require(len(vals) == 2 and vals[1] != 0, 'ratio requires 2 values with nonzero denominator')
        res = vals[0] / vals[1]
    elif op == 'pct_change':
        require(len(vals) == 2 and vals[0] != 0, 'pct_change requires [base, new] with nonzero base')
        res = (vals[1] - vals[0]) / vals[0]
    elif op == 'product':
        res = math.prod(vals)
    elif op == 'scale_values':
        factor = args.get('operand')
        require(finite(factor), 'scale_values requires finite operand')
        res = [_r(v * factor) for v in vals]
        return dict(operation=op, operand=factor, result=res)
    elif op == 'add_values':
        delta = args.get('operand')
        require(finite(delta), 'add_values requires finite operand')
        res = [_r(v + delta) for v in vals]
        return dict(operation=op, operand=delta, result=res)
    else:
        raise ValueError(f'unknown operation: {op}')
    require(finite(res), 'nonfinite calculation result')
    return dict(operation=op, result=_r(res, 6))


def copied_covariates(task, evidence, edits):
    """Report repeated literal copies of a known-future non-target covariate at matching times."""
    axis = task['axis']['forecast']
    kind = task['axis']['kind']
    replacements = {
        axis_epoch(axis[edit['index']], kind): edit['after']
        for edit in edits
        if edit['after'] != edit['before']
    }
    if len(replacements) < 3:
        return []
    matches = defaultdict(set)
    for item in evidence.values():
        if not isinstance(item, dict):
            continue
        if item.get('window') == 'history':
            continue
        cols = item.get('columns')
        rows = item.get('values')
        times = item.get('timestamps')
        if not (isinstance(cols, list) and isinstance(rows, list) and isinstance(times, list)):
            continue
        for c_idx, col in enumerate(cols):
            if (
                not isinstance(col, dict)
                or col.get('visibility') != 'known_future'
                or not col.get('name')
                or col['name'] == task['forecast']['name']
                or col.get('kind') in ('calendar', 'known_future_plan')
            ):
                continue
            key = (col.get('id'), col['name'], col.get('field'))
            for t, row in zip(times, rows, strict=True):
                if c_idx >= len(row):
                    continue
                val = row[c_idx]
                if finite(val) and replacements.get(axis_epoch(t, kind)) == val:
                    matches[key].add(val)
    return [dict(name=name, distinct_values=len(vs)) for (_, name, _), vs in matches.items() if len(vs) >= 3]


ANALYZE_CONTEXT_TOOL = tool(
    'analyze_context',
    'Analyze statistical relationships between delivered context and observed target history (never prescribes edits). '
    'Modes: "screen" (rank numeric covariates by lag correlation with history; omit ids to screen all), '
    '"continuous" (lag correlations + quartile-bin target stats for one numeric context), '
    '"categorical" (state-grouped historical target stats + future state counts; pass field for structured records), '
    '"event_response" (historical target delta curve before/after events with grid snapping).',
    obj(
        dict(
            mode=enum('screen', 'continuous', 'categorical', 'event_response'),
            id=integer(0, 1000),
            ids=array(integer(0, 1000), 1, 32),
            field=string(100),
            top_k=integer(1, 16),
            pre_steps=integer(0, 6),
            post_steps=integer(1, 24),
        ),
        required=['mode'],
    ),
)

INSPECT_SUPPORT_TOOL = tool(
    'inspect_context_support',
    'Align 1 to 4 context IDs to the forecast window (default) alongside Y0 and historical same-cycle baseline, '
    'or to the history window alongside observed target values. Dynamic paging fits up to 48 rows per call.',
    obj(
        dict(
            ids=array(integer(0, 1000), 1, 4),
            window=enum('forecast', 'history'),
            field=string(100),
            start=integer(0, 100000),
            count=integer(1, 48),
        ),
        required=['ids'],
    ),
)

READ_CONTEXT_TOOL = tool(
    'read_context',
    'Read raw records of one context ID (background profile/text, event log, or raw covariate slice). '
    'Supports optional window ("forecast", "history", "all"), start, and count (1..48).',
    obj(
        dict(
            id=integer(0, 1000),
            window=enum('forecast', 'history', 'all'),
            start=integer(0, 100000),
            count=integer(1, 48),
        ),
        required=['id'],
    ),
)

CALCULATE_TOOL = tool(
    'calculate',
    'Bounded arithmetic on supplied numbers. Scalar ops: sum, mean, median, difference, ratio, pct_change, product. '
    'Batch ops: scale_values / add_values (require operand).',
    obj(
        dict(
            operation=enum('sum', 'mean', 'median', 'difference', 'ratio', 'pct_change', 'product', 'scale_values', 'add_values'),
            values=array(number(), 1, 64),
            operand=number(),
        ),
        required=['operation', 'values'],
    ),
)
