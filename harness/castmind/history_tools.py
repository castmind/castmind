"""History overview, unified history analysis, native cycle baselines, and flexible history reader."""
from collections import defaultdict
from datetime import datetime
import math
from statistics import fmean, median, pstdev

from castmind.schema_codec import canonical, enum, finite, integer, obj, require, tool

PAGE_CHAR_LIMIT = 6000
MAX_HISTORY_READ = 48


def _r(value, digits=4):
    if value is None or not finite(value):
        return None
    val = round(float(value), digits)
    return 0.0 if val == -0.0 else val


def parse_instant(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None


def axis_label(point, kind):
    if kind == 'index':
        return f'index:{point}'
    dt = parse_instant(point)
    return dt.isoformat(sep=' ') if dt is not None else str(point)


def _quantiles(sorted_vals):
    n = len(sorted_vals)
    if n == 0:
        return {}
    def q(p):
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return sorted_vals[lo]
        return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])
    return dict(min=_r(sorted_vals[0]), p25=_r(q(0.25)), median=_r(q(0.5)), p75=_r(q(0.75)), max=_r(sorted_vals[-1]))


def observed_history(task):
    h = task['history']
    values = h['values']
    mask = h.get('observed_mask')
    if mask is None:
        return [float(v) if finite(v) else None for v in values]
    return [float(v) if (m and finite(v)) else None for v, m in zip(values, mask, strict=True)]


def step_seconds(task):
    axis = task['axis']
    if axis['kind'] != 'timestamp' or len(axis['history']) < 2:
        return None
    t0 = parse_instant(axis['history'][0])
    t1 = parse_instant(axis['history'][1])
    if t0 is None or t1 is None:
        return None
    delta = (t1 - t0).total_seconds()
    return delta if delta > 0 else None


def _autocorr(vals, lag):
    pairs = [(vals[i], vals[i - lag]) for i in range(lag, len(vals)) if vals[i] is not None and vals[i - lag] is not None]
    if len(pairs) < 4:
        return None
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    mx, my = fmean(xs), fmean(ys)
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((a - mx) * (b - my) for a, b in pairs)
    return cov / math.sqrt(vx * vy)


def same_cycle_baseline(task):
    """Compute data-native historical cycle baselines purely from delivered history timestamps.

    Never guesses timezones: matches forecast timestamps against historical timestamps using
    the exact timezone/clock representation present in the delivered axis.
    """
    axis = task['axis']
    vals = observed_history(task)
    step = step_seconds(task)
    if axis['kind'] != 'timestamp' or step is None:
        return dict(mode='none', per_forecast_step=[None] * len(axis['forecast']), note='No timestamp cycle baseline.')

    ht = [parse_instant(t) for t in axis['history']]
    ft = [parse_instant(t) for t in axis['forecast']]
    if any(t is None for t in ht) or any(t is None for t in ft):
        return dict(mode='none', per_forecast_step=[None] * len(axis['forecast']), note='Unparseable timestamps.')

    # Sub-daily data (step <= 3h): group by (hour, minute) AND timezone-invariant (weekday, hour, minute);
    # Daily data (step >= 12h): group by weekday (0=Mon..6=Sun).
    if step <= 10800:
        buckets = defaultdict(list)
        weekly_buckets = defaultdict(list)
        for dt, v in zip(ht, vals, strict=True):
            if v is not None:
                buckets[(dt.hour, dt.minute)].append(v)
                weekly_buckets[(dt.weekday(), dt.hour, dt.minute)].append(v)
        # Require repeated cycles (>=2 observations in at least some buckets)
        if not any(len(xs) >= 2 for xs in buckets.values()):
            return dict(mode='insufficient_cycles', per_forecast_step=[None] * len(ft),
                        note='History shorter than two daily cycles.')
        per_step = []
        weekly_per_step = []
        weekly_hits = 0
        for dt in ft:
            xs = buckets.get((dt.hour, dt.minute), [])
            per_step.append(dict(median=_r(median(xs)), count=len(xs)) if xs else None)
            wxs = weekly_buckets.get((dt.weekday(), dt.hour, dt.minute), [])
            if wxs:
                weekly_hits += 1
                weekly_per_step.append(dict(median=_r(median(wxs)), count=len(wxs)))
            else:
                weekly_per_step.append(None)
        has_weekly = weekly_hits >= max(1, int(0.8 * len(ft)))
        out = dict(
            mode='same_clock_time',
            per_forecast_step=per_step,
            note='Historical median at the same delivered clock time (mixes all days of week; prefer weekly_slot when available).',
        )
        if has_weekly:
            out['weekly_slot_per_step'] = weekly_per_step
            out['weekly_slot_note'] = (
                'Historical median at the exact same (weekday, hour, minute) on the delivered axis '
                '(timezone-invariant; preserves weekday vs weekend phase).'
            )
        return out

    if step >= 43200:
        buckets = defaultdict(list)
        for dt, v in zip(ht, vals, strict=True):
            if v is not None:
                buckets[dt.weekday()].append(v)
        if not any(len(xs) >= 2 for xs in buckets.values()):
            return dict(mode='insufficient_cycles', per_forecast_step=[None] * len(ft),
                        note='History shorter than two weekly cycles.')
        weekday_names = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')
        per_step = []
        for dt in ft:
            xs = buckets.get(dt.weekday(), [])
            per_step.append(
                dict(weekday=weekday_names[dt.weekday()], median=_r(median(xs)),
                     zero_rate=_r(sum(v == 0 for v in xs) / len(xs), 3), count=len(xs))
                if xs else None
            )
        return dict(
            mode='same_weekday',
            per_forecast_step=per_step,
            note='Historical median and zero-rate on the same weekday.',
        )

    return dict(mode='none', per_forecast_step=[None] * len(ft), note='Unsupported cycle step.')


def history_overview(task):
    """Zero-call compact target-history summary card for initial prompts."""
    vals = observed_history(task)
    axis = task['axis']
    obs = [v for v in vals if v is not None]
    n = len(vals)
    missing = n - len(obs)
    sorted_obs = sorted(obs)
    mean_v = fmean(obs) if obs else None
    std_v = pstdev(obs) if len(obs) > 1 else 0.0
    zero_count = sum(v == 0 for v in obs)

    # Short recent slope (last 6 observed points)
    recent_obs = [(i, v) for i, v in enumerate(vals) if v is not None][-6:]
    slope = None
    if len(recent_obs) >= 2:
        slope = (recent_obs[-1][1] - recent_obs[0][1]) / max(1, recent_obs[-1][0] - recent_obs[0][0])

    # Candidate periodic lags
    ac = {}
    for lag in (1, 6, 7, 12, 24, 48, 168):
        if lag < n // 2 + 1:
            r = _autocorr(vals, lag)
            if r is not None:
                ac[f'lag_{lag}'] = _r(r, 3)

    # Step-to-step constancy (detects piecewise-constant step-level series without domain rules)
    consec_pairs = [(a, b) for a, b in zip(vals, vals[1:]) if a is not None and b is not None]
    zero_diff_rate = (
        sum(abs(b - a) <= 1e-12 for a, b in consec_pairs) / len(consec_pairs)
        if consec_pairs else 0.0
    )
    trailing_const_run = 0
    if obs:
        last_v = obs[-1]
        for v in reversed(obs):
            if abs(v - last_v) <= 1e-12:
                trailing_const_run += 1
            else:
                break

    # Recent 8 points preview
    tail_start = max(0, n - 8)
    recent_tail = [
        dict(index=i, timestamp=axis_label(axis['history'][i], axis['kind']), value=_r(vals[i]))
        for i in range(tail_start, n)
    ]

    return dict(
        target_name=task['history']['name'],
        target_unit=task['history']['unit'],
        frequency=task.get('frequency'),
        forecast_origin=task.get('forecast_origin'),
        history_steps=n,
        observed_steps=len(obs),
        missing_steps=missing,
        missing_rate=_r(missing / n, 4) if n else 0.0,
        zero_rate=_r(zero_count / len(obs), 4) if obs else 0.0,
        zero_diff_rate=_r(zero_diff_rate, 4),
        trailing_constant_run=trailing_const_run,
        mean=_r(mean_v),
        std=_r(std_v),
        quantiles=_quantiles(sorted_obs),
        recent_slope_per_step=_r(slope),
        autocorrelation=ac,
        recent_8_points=recent_tail,
    )


def y0_overview(task, y0):
    """Compact summary of immutable Y0 compared against history and same-cycle baseline."""
    vals = observed_history(task)
    obs = [v for v in vals if v is not None]
    last_obs = obs[-1] if obs else None
    sorted_y0 = sorted(y0)
    cycle = same_cycle_baseline(task)
    cycle_medians = [x['median'] for x in cycle['per_forecast_step'] if x is not None and x.get('median') is not None]
    cycle_diff = None
    if cycle_medians and len(cycle_medians) == len(y0):
        diffs = [a - b for a, b in zip(y0, cycle_medians, strict=True)]
        cycle_diff = dict(
            mode=cycle['mode'],
            mean_y0_minus_cycle=_r(fmean(diffs)),
            max_abs_diff=_r(max(abs(d) for d in diffs)),
        )
    weekly_diff = None
    w_steps = cycle.get('weekly_slot_per_step')
    if w_steps and len(w_steps) == len(y0):
        paired = [(a, x['median']) for a, x in zip(y0, w_steps, strict=True) if x is not None and x.get('median') is not None]
        b_counts = [x['count'] for a, x in zip(y0, w_steps, strict=True) if x is not None and x.get('median') is not None]
        if paired:
            w_diffs = [a - b for a, b in paired]
            y0_med = median(a for a, _ in paired)
            wk_med = median(b for _, b in paired)
            weekly_diff = dict(
                mode='same_weekly_slot',
                matched_steps=len(paired),
                mean_y0_minus_weekly_slot=_r(fmean(w_diffs)),
                max_abs_diff=_r(max(abs(d) for d in w_diffs)),
                y0_to_weekly_median_ratio=_r(y0_med / wk_med, 3) if abs(wk_med) > 1e-6 else None,
                min_bucket_count=min(b_counts),
                median_bucket_count=_r(median(b_counts), 1),
            )
            if min(b_counts) == 1:
                weekly_diff['single_day_snapshot'] = True
    out = dict(
        horizon=len(y0),
        mean=_r(fmean(y0)),
        std=_r(pstdev(y0) if len(y0) > 1 else 0.0),
        quantiles=_quantiles(sorted_y0),
        zero_count=sum(abs(v) <= 1e-9 for v in y0),
        negative_count=sum(v < 0 for v in y0),
        first_step_jump_from_last_history=_r(y0[0] - last_obs) if last_obs is not None else None,
        vs_same_cycle_baseline=cycle_diff,
    )
    if weekly_diff is not None:
        out['vs_same_weekly_slot'] = weekly_diff
    return out


def analyze_history(task, args):
    """Unified history diagnostic replacing overlapping v3 diagnostics & broken inspect_history_context."""
    aspect = args.get('aspect', 'all')
    vals = observed_history(task)
    axis = task['axis']
    n = len(vals)
    obs = [v for v in vals if v is not None]
    require(bool(obs), 'no observed history values')
    mean_v = fmean(obs)
    std_v = pstdev(obs) if len(obs) > 1 else 0.0
    out = dict(aspect=aspect, history_steps=n, target_unit=task['history']['unit'])

    if aspect in ('all', 'dynamics'):
        # Split into 3 chronological segments to summarize level/volatility evolution
        seg_size = max(1, n // 3)
        regimes = []
        for idx, start in enumerate(range(0, n, seg_size)):
            end = min(n, start + seg_size) if idx < 2 else n
            seg_obs = [v for v in vals[start:end] if v is not None]
            if seg_obs:
                regimes.append(dict(
                    range=[start, end - 1],
                    start_ts=axis_label(axis['history'][start], axis['kind']),
                    end_ts=axis_label(axis['history'][end - 1], axis['kind']),
                    mean=_r(fmean(seg_obs)),
                    median=_r(median(seg_obs)),
                    std=_r(pstdev(seg_obs) if len(seg_obs) > 1 else 0.0),
                ))
            if end == n:
                break
        # Monotonic runs (largest 5 & most recent 4)
        runs = []
        for i in range(1, n):
            if vals[i - 1] is None or vals[i] is None:
                continue
            diff = vals[i] - vals[i - 1]
            direction = 'rise' if diff > 0 else 'fall' if diff < 0 else 'flat'
            if runs and runs[-1]['end'] == i - 1 and runs[-1]['direction'] == direction:
                runs[-1]['end'] = i
            else:
                runs.append(dict(start=i - 1, end=i, direction=direction))
        for r in runs:
            r['steps'] = r['end'] - r['start']
            r['net_change'] = _r(vals[r['end']] - vals[r['start']])
            r['start_ts'] = axis_label(axis['history'][r['start']], axis['kind'])
            r['end_ts'] = axis_label(axis['history'][r['end']], axis['kind'])
        largest_runs = sorted(runs, key=lambda x: -abs(x['net_change']))[:5]
        recent_runs = runs[-4:]
        out['dynamics'] = dict(
            overall_mean=_r(mean_v),
            overall_std=_r(std_v),
            regimes=regimes,
            largest_movements=largest_runs,
            recent_movements=recent_runs,
        )

    if aspect in ('all', 'seasonality'):
        ac = {}
        for lag in (1, 2, 4, 6, 7, 12, 24, 48, 96, 168):
            if lag < n - 3:
                r = _autocorr(vals, lag)
                if r is not None:
                    ac[str(lag)] = _r(r, 3)
        profile = {}
        step = step_seconds(task)
        if axis['kind'] == 'timestamp' and step is not None:
            ht = [parse_instant(t) for t in axis['history']]
            if all(t is not None for t in ht):
                if step <= 10800:
                    by_hour = defaultdict(list)
                    for dt, v in zip(ht, vals, strict=True):
                        if v is not None:
                            by_hour[dt.hour].append(v)
                    if len(by_hour) >= 4:
                        profile = dict(
                            granularity='delivered_clock_hour',
                            note='Grouped by delivered timestamp hour (no timezone guess).',
                            by_hour={
                                str(h): dict(median=_r(median(xs)), count=len(xs))
                                for h, xs in sorted(by_hour.items())
                            },
                        )
                elif step >= 43200:
                    names = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')
                    by_wd = defaultdict(list)
                    for dt, v in zip(ht, vals, strict=True):
                        if v is not None:
                            by_wd[dt.weekday()].append(v)
                    if len(by_wd) >= 4:
                        profile = dict(
                            granularity='weekday',
                            by_weekday={
                                names[w]: dict(
                                    median=_r(median(xs)),
                                    mean=_r(fmean(xs)),
                                    zero_rate=_r(sum(v == 0 for v in xs) / len(xs), 3),
                                    count=len(xs),
                                )
                                for w, xs in sorted(by_wd.items())
                            },
                        )
        out['seasonality'] = dict(autocorrelation=ac, cycle_profile=profile)

    if aspect in ('all', 'anomalies'):
        jumps = []
        for i in range(1, n):
            if vals[i - 1] is not None and vals[i] is not None:
                d = vals[i] - vals[i - 1]
                jumps.append((abs(d), i, d, vals[i - 1], vals[i]))
        top_jumps = [
            dict(
                index=i,
                timestamp=axis_label(axis['history'][i], axis['kind']),
                before=_r(b),
                after=_r(a),
                delta=_r(d),
            )
            for _, i, d, b, a in sorted(jumps, key=lambda x: -x[0])[:6]
        ]
        outliers = []
        if std_v > 1e-12:
            for i, v in enumerate(vals):
                if v is not None and abs(v - mean_v) >= 2.5 * std_v:
                    outliers.append(dict(
                        index=i,
                        timestamp=axis_label(axis['history'][i], axis['kind']),
                        value=_r(v),
                        z_score=_r((v - mean_v) / std_v, 2),
                    ))
        missing_indices = [i for i, v in enumerate(vals) if v is None]
        zero_indices = [i for i, v in enumerate(vals) if v is not None and v == 0]
        out['anomalies'] = dict(
            top_step_jumps=top_jumps,
            extreme_points_gt_2p5_std=outliers[:8],
            missing_count=len(missing_indices),
            missing_indices_preview=missing_indices[:16],
            zero_count=len(zero_indices),
            zero_indices_preview=zero_indices[:16],
        )

    return out


def read_history(task, args, *, max_points=MAX_HISTORY_READ):
    """Flexible history reader; legacy limit 48, caller-specific cap, unchanged character budget."""
    vals = observed_history(task)
    axis = task['axis']
    n = len(vals)
    window = args.get('window', 'recent')
    count = min(args.get('count', 24), max_points)
    if window == 'recent':
        start = max(0, n - count)
    else:
        start = args.get('start', 0)
    require(0 <= start < n, f'start {start} outside history length {n}')

    for k in range(min(count, n - start), 0, -1):
        end = start + k
        points = [
            dict(index=i, timestamp=axis_label(axis['history'][i], axis['kind']), value=_r(vals[i]))
            for i in range(start, end)
        ]
        page = dict(
            window=window,
            start=start,
            total=n,
            next_start=end if end < n else None,
            target_unit=task['history']['unit'],
            points=points,
        )
        if len(canonical(page)) <= PAGE_CHAR_LIMIT:
            return page
    raise ValueError('even one history point exceeds page budget')


ANALYZE_HISTORY_TOOL = tool(
    'analyze_history',
    'Analyze target history patterns: dynamics (regimes, largest/recent movements), '
    'seasonality (autocorrelation and native clock/weekday profile), and anomalies (jumps, outliers, zeros, gaps).',
    obj(
        dict(aspect=enum('all', 'dynamics', 'seasonality', 'anomalies')),
        required=[],
    ),
)

READ_HISTORY_TOOL = tool(
    'read_history',
    'Read raw target history observations. Use window="recent" for the latest points, '
    'or window="range" with start and count (capped at 48 per page with next_start).',
    obj(
        dict(
            window=enum('recent', 'range'),
            start=integer(0, 100000),
            count=integer(1, 10000),
        ),
        required=[],
    ),
)
