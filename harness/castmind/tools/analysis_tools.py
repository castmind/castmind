"""Bounded target diagnostics and the shared context analysis adapter."""
import math
from statistics import fmean, median, pstdev, pvariance

from castmind import context_tools
from castmind import history_tools
from castmind.schema_codec import canonical, require, validate
from castmind.contract import frozen_tool_schemas

PAGE_CHAR_LIMIT = history_tools.PAGE_CHAR_LIMIT
ASPECTS = ('dynamics', 'seasonality', 'decomposition', 'changepoints', 'anomalies')


def _bounded(result):
    # Preserve complete records and scalar diagnostics while trimming long previews.
    while len(canonical(result)) > PAGE_CHAR_LIMIT:
        lists = []
        def visit(value):
            if isinstance(value, dict):
                for child in value.values():
                    visit(child)
            elif isinstance(value, list) and value:
                lists.append(value)
        visit(result)
        require(bool(lists), 'analysis_metadata_exceeds_page_limit')
        max(lists, key=lambda value: len(canonical(value))).pop()
        result['truncated'] = True
    return result


def _finite_series(task):
    values = history_tools.observed_history(task)
    indices = [i for i, value in enumerate(values) if value is not None]
    require(bool(indices), 'no observed history values')
    # Interpolation preserves cycle phase across gaps; endpoints use the nearest observation.
    series = [values[indices[0]]] * len(values)
    for start, end in zip(indices, indices[1:]):
        for i in range(start, end):
            series[i] = values[start] + (values[end] - values[start]) * (i - start) / (end - start)
    series[indices[-1]:] = [values[indices[-1]]] * (len(values) - indices[-1])
    return values, series


def _quantile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _fit(points):
    xs, ys = zip(*points)
    mx, my = fmean(xs), fmean(ys)
    xx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in points) / xx if xx else 0.
    noise = sum((y - my - slope * (x - mx)) ** 2 for x, y in points) / max(1, len(ys) - 2)
    return slope, my - slope * mx, noise / xx if xx else 0.


def _spectrum(series):
    # shortcut: a trailing 512-point window bounds DFT cost; use a longer window for longer cycles.
    series = series[-512:]
    n = len(series)
    if n < 4:
        return []
    slope, intercept, _ = _fit(list(enumerate(series)))
    detrended = [v - intercept - slope * i for i, v in enumerate(series)]
    power = [0.]
    for k in range(1, n // 2 + 1):
        angle = 2 * math.pi * k / n
        # Trigonometric recurrence avoids two transcendental calls per sample.
        c, s = math.cos(angle), math.sin(angle)
        real = imag = 0.
        cr, si = 1., 0.
        for value in detrended:
            real += value * cr
            imag += value * si
            cr, si = cr * c - si * s, si * c + cr * s
        power.append((real * real + imag * imag) * (1 if 2 * k == n else 2))
    total = sum(power)
    if total <= 1e-20 * max(1., sum(v * v for v in series)):
        return []
    return [dict(period=float(n / k), relative_power=power[k] / total)
            for k in sorted(range(1, len(power)), key=lambda k: -power[k])[:3]
            if power[k] > total * 1e-12]


def make_analyze_series_tool(task):
    schema = frozen_tool_schemas(['analyze_series'])[0]['function']['parameters']

    def analyze_series(args):
        validate(args, schema)
        aspect = args.get('aspect', 'all')
        selected = ASPECTS if aspect == 'all' else (aspect,)
        values, series = _finite_series(task)
        observed = [v for v in values if v is not None]
        n = len(values)
        out = {}
        shared = history_tools.analyze_history(task, dict(aspect=aspect))
        periods = _spectrum(series) if set(selected) & {'seasonality', 'decomposition'} else []
        if 'dynamics' in selected:
            indices = [i for i, v in enumerate(values) if v is not None]
            slope = _fit(list(zip(indices, observed)))[0] if len(observed) > 1 else 0.
            changes = [b - a for a, b in zip(values, values[1:]) if a is not None and b is not None]
            run = 0
            for value in reversed(values):
                if value is None or values[-1] is None or abs(value - values[-1]) > 1e-12:
                    break
                run += 1
            out['dynamics'] = dict(
                trend_slope=slope, zero_diff_rate=sum(abs(v) <= 1e-12 for v in changes) / max(1, len(changes)),
                trailing_constant_run=run,
                quantiles=dict(zip(('min', 'p25', 'median', 'p75', 'max'),
                                   (_quantile(observed, q) for q in (0, .25, .5, .75, 1)))),
                volatility=pstdev(changes) if changes else 0.,
                overall_std=shared['dynamics']['overall_std'],
                regimes=shared['dynamics']['regimes'])
        if 'seasonality' in selected:
            correlations = []
            for lag in range(1, min(n // 2, 512) + 1):
                pairs = [(values[i - lag], values[i]) for i in range(lag, n)
                         if values[i - lag] is not None and values[i] is not None]
                if len(pairs) >= 4:
                    a, b = zip(*pairs)
                    ma, mb = fmean(a), fmean(b)
                    if pstdev(a) > 1e-12 and pstdev(b) > 1e-12:
                        corr = fmean((x - ma) * (y - mb) for x, y in pairs) / (pstdev(a) * pstdev(b))
                        correlations.append(dict(lag=lag, acf=max(-1., min(1., corr))))
            out['seasonality'] = dict(acf_top_lags=sorted(correlations, key=lambda row: -row['acf'])[:5],
                                      fft_dominant_periods=periods,
                                      missing_handling='linear_interpolation_for_fft_and_decomposition')
        if 'decomposition' in selected:
            period = min(n // 2, max(2, round(periods[0]['period']))) if periods else None
            width = period or min(n, 5)
            left, right = (width - 1) // 2, width // 2
            padded = [series[0]] * left + series + [series[-1]] * right
            trend = [fmean(padded[i:i + width]) for i in range(n)]
            detrended = [v - t for v, t in zip(series, trend)]
            seasonal = [0.] * n
            if period is not None:
                profile = [fmean(detrended[i::period]) for i in range(period)]
                center = fmean(profile)
                seasonal = [profile[i % period] - center for i in range(n)]
            residual = [v - t - s for v, t, s in zip(series, trend, seasonal)]
            variance = pvariance(residual)
            def strength(component):
                denominator = pvariance([a + b for a, b in zip(component, residual)])
                return max(0., min(1., 1 - variance / denominator)) if denominator > 1e-20 else 0.
            out['decomposition'] = dict(method='moving_average_additive', trend_strength=strength(trend),
                                        seasonal_strength=strength(seasonal), residual_std=pstdev(residual),
                                        dominant_period=period)
        if 'changepoints' in selected:
            window = min(24, max(4, n // 10))
            candidates = []
            for i in range(window, n - window + 1):
                before = [(j, values[j]) for j in range(i - window, i) if values[j] is not None]
                after = [(j, values[j]) for j in range(i, i + window) if values[j] is not None]
                if min(len(before), len(after)) < 3:
                    continue
                a, b = [v for _, v in before], [v for _, v in after]
                sa, _, va = _fit(before)
                sb, _, vb = _fit(after)
                floor = max(1e-12, pstdev(observed) * 1e-9)
                mean_z = float((fmean(b) - fmean(a)) / max(floor, math.sqrt(pvariance(a) / len(a) + pvariance(b) / len(b))))
                slope_z = float((sb - sa) / max(floor, math.sqrt(va + vb)))
                if max(abs(mean_z), abs(slope_z)) >= 3:
                    candidates.append(dict(index=i, timestamp=task['axis']['history'][i],
                                           before_mean=float(fmean(a)), after_mean=float(fmean(b)),
                                           mean_z_score=mean_z, slope_z_score=slope_z,
                                           before_slope=sa, after_slope=sb))
            chosen = []
            for row in sorted(candidates, key=lambda r: -max(abs(r['mean_z_score']), abs(r['slope_z_score']))):
                if all(abs(row['index'] - other['index']) >= window for other in chosen):
                    chosen.append(row)
                if len(chosen) == 3:
                    break
            out['changepoints'] = dict(window=window, significance_z=3, points=sorted(chosen, key=lambda r: r['index']))
        if 'anomalies' in selected:
            q1, med, q3 = (_quantile(observed, q) for q in (.25, .5, .75))
            iqr = q3 - q1
            mad = median(abs(v - med) for v in observed)
            iqr_points, mad_points = [], []
            for i, value in enumerate(values):
                if value is None:
                    continue
                row = dict(index=i, timestamp=task['axis']['history'][i], value=value)
                if value < q1 - 1.5 * iqr or value > q3 + 1.5 * iqr:
                    iqr_points.append(row)
                if abs(value - med) > max(1e-12, 3.5 * 1.4826 * mad):
                    mad_points.append(row)
            baseline = history_tools.same_cycle_baseline(task)
            slots = baseline.get('weekly_slot_per_step', baseline['per_forecast_step'])
            counts = [slot['count'] if slot else 0 for slot in slots]
            out['anomalies'] = dict(iqr_outliers=iqr_points[:8], mad_outliers=mad_points[:8],
                                    iqr_outlier_count=len(iqr_points), mad_outlier_count=len(mad_points),
                                    missing_count=n - len(observed), zero_count=sum(v == 0 for v in observed),
                                    same_cycle_baseline=dict(mode=baseline['mode'], min_bucket_count=min(counts, default=0),
                                                             single_day_snapshot=any(c == 1 for c in counts)))
        return _bounded(out)

    return analyze_series


def make_analyze_context_tool(task):
    schema = frozen_tool_schemas(['analyze_context'])[0]['function']['parameters']

    def analyze_context(args):
        validate(args, schema)
        valid_ids = list(range(len(task.get('contexts', []))))
        if 'ids' in args:
            require(all(0 <= i < len(valid_ids) for i in args['ids']),
                    f'valid context id required (valid ids: {valid_ids})')
        if args.get('mode') != 'screen':
            cid = args.get('id')
            require(cid is not None and 0 <= cid < len(valid_ids),
                    f'valid context id required (valid ids: {valid_ids})')
        return _bounded(context_tools.analyze_context(task, args))

    return analyze_context
