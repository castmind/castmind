"""Validated forecast iteration and diagnostics using only origin-visible evidence."""
import re
from statistics import fmean, pstdev

from castmind.context_tools import align_context_to_window, context_category, extract_numeric_series
from castmind.history_tools import observed_history, same_cycle_baseline
from castmind.schema_codec import canonical, finite, require, validate
from castmind.si.physical_constraints import resolve_effective_constraints
from castmind.contract import frozen_tool_schemas
from castmind.workbench import _diff
from .analysis_tools import _bounded, PAGE_CHAR_LIMIT


def _schema(name):
    return frozen_tool_schemas([name])[0]['function']['parameters']


def make_simulate_forecast_tool(workbench, *, step_counter=None, verify_fn=None):
    schema = _schema('simulate_forecast')

    def simulate_forecast(args):
        validate(args, schema)
        step = step_counter() if step_counter is not None else 0
        res = workbench.simulate(
            args['base_candidate_id'], args['operations'], args['hypothesis'],
            counterfactual=args.get('counterfactual', False), step_index=step)
        if verify_fn is not None:
            v = verify_fn({'candidate_id': res['candidate_id']})
            res['verification'] = dict(status=v['status'], warnings=v['warnings'], checks=v['checks'])
        values = res['values']
        res['summary'] = dict(min=min(values), max=max(values), mean=fmean(values))
        res['diff_vs_parent'] = res['diff_vs_base']
        if len(values) > 128 or len(canonical(res)) > PAGE_CHAR_LIMIT:
            res.pop('values')
            res['values_preview'] = values[:16] + values[max(16, len(values) - 16):]
            res['horizon'] = len(values)
            res['values_omitted_count'] = max(0, len(values) - 32)
            if len(canonical(res)) > PAGE_CHAR_LIMIT:
                res = _bounded(res)
                res['values_omitted_count'] = len(values) - len(res.get('values_preview', []))
                res['truncated'] = True
        return res

    return simulate_forecast


def _case_intervals(evidence, horizon):
    """Accept retrieved quant_hint envelopes or direct q10/q90 residual intervals.

    Scalars apply to all steps; arrays must cover the entire forecast horizon.
    Multiple cases form an empirical envelope, never an inferred target interval.
    """
    intervals = []

    def visit(item):
        if isinstance(item, dict):
            if 'q10' in item and 'q90' in item:
                lo, hi = item['q10'], item['q90']
                lo = [lo] * horizon if finite(lo) else lo
                hi = [hi] * horizon if finite(hi) else hi
                if (isinstance(lo, (list, tuple)) and isinstance(hi, (list, tuple))
                        and len(lo) == len(hi) == horizon
                        and all(finite(a) and finite(b) and a <= b for a, b in zip(lo, hi))):
                    intervals.append((lo, hi))
            else:
                for key in ('findings', 'quant_hint', 'quant_hints', 'residual_intervals', 'residuals', 'cases'):
                    if key in item:
                        visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(evidence)
    if not intervals:
        return None
    return ([min(lo[i] for lo, _ in intervals) for i in range(horizon)],
            [max(hi[i] for _, hi in intervals) for i in range(horizon)])


def make_verify_forecast_tool(task, workbench, *, case_evidence_fn=None, physical_constraints=None, constraint_registry=None):
    """case_evidence_fn() supplies retrieved residual evidence, never future labels."""
    schema = _schema('verify_forecast')
    def verify_forecast(args):
        validate(args, schema)
        cid, compare_id = args['candidate_id'], args.get('compare_with', 'C0')
        cand, anchor, compare = workbench.get(cid), workbench.get('C0'), workbench.get(compare_id)
        values, base = cand.values, anchor.values
        history = observed_history(task)
        observed = [v for v in history if v is not None]
        require(bool(observed), 'no observed history values')
        scale = max(pstdev(observed), abs(fmean(observed)) * .1, 1e-12)
        evidence = (case_evidence_fn() if case_evidence_fn is not None else
                    getattr(workbench, 'retrieved_quant_hints', getattr(workbench, 'quant_hints', [])))
        intervals = _case_intervals(evidence, len(values))
        residuals = [v - b for v, b in zip(values, base, strict=True)]
        case_outside = ([i for i, (r, lo, hi) in enumerate(zip(residuals, *intervals))
                         if not lo <= r <= hi] if intervals else [])
        supported = intervals is not None and not case_outside
        checks = {}
        q = anchor.quantiles
        outside = [i for i, v in enumerate(values) if not q['q10'][i] <= v <= q['q90'][i]]
        excursion = max(max(q['q10'][i] - v, v - q['q90'][i], 0.) /
                        max(q['q90'][i] - q['q10'][i], scale) for i, v in enumerate(values))
        c0_scale = max(fmean(abs(b) for b in base), 1e-6)
        band_excursion = max(max(q['q10'][i] - v, v - q['q90'][i], 0.) /
                             max(q['q90'][i] - q['q10'][i], .25 * c0_scale, 1e-6)
                             for i, v in enumerate(values))
        mean_abs_diff = fmean(abs(v - b) for v, b in zip(values, base))
        relative_c0_shift = mean_abs_diff / c0_scale
        fraction = len(outside) / len(values)
        extreme_relative_shift = (
            (fraction > .5 and band_excursion > 5.0 and relative_c0_shift > 3.0)
            or (relative_c0_shift > 10.0 and mean_abs_diff > .5 * scale)
        )
        # A statistical interval alone cannot veto a candidate. Extreme shifts are
        # blocked independently of residual hints; hard physical checks run below.
        strong = fraction > .6 and excursion > 1.5 and not extreme_relative_shift
        status = ('FAIL' if extreme_relative_shift else
                  'WARN' if fraction > .35 or excursion > .5 else 'PASS')
        checks['quantile_band_check'] = dict(status=status, outside_steps=outside,
                                            outside_fraction=fraction, max_normalized_excursion=excursion,
                                            supporting_case_residual_evidence=supported,
                                            max_band_excursion=band_excursion,
                                            relative_c0_shift=relative_c0_shift,
                                            warnings=['extreme_relative_c0_shift'] if extreme_relative_shift
                                            else ['STRONG_WARN'] if strong else [])
        if strong:
            # A scalar marker survives bounded previews even on long horizons.
            checks['quantile_band_check']['severity'] = 'STRONG_WARN'
        cycle = same_cycle_baseline(task)
        primary = cycle.get('weekly_slot_per_step', cycle['per_forecast_step'])
        slots = [slot or daily for slot, daily in zip(primary, cycle['per_forecast_step'])]
        counts = [slot['count'] for slot in slots if slot]
        snapshot = bool(counts) and min(counts) == 1
        deviations = [abs(v - slot['median']) / scale for v, slot in zip(values, slots) if slot]
        toward_snapshot = [i for i, (v, b, slot) in enumerate(zip(values, base, slots))
                           if slot and slot['count'] == 1 and abs(v - b) > 1e-12
                           and abs(v - slot['median']) < abs(b - slot['median'])]
        checks['statistical_baseline_check'] = dict(
            status='WARN' if snapshot or any(d > 3 for d in deviations) else 'PASS',
            mode=cycle['mode'], matched_steps=len(counts), min_bucket_count=min(counts, default=0),
            single_day_snapshot=snapshot, steps_toward_snapshot=toward_snapshot,
            max_normalized_deviation=max(deviations, default=0.),
            warnings=['single_day_snapshot'] if snapshot else [])
        checks['case_calibration_check'] = dict(
            status='skipped_no_cases' if intervals is None else 'WARN' if case_outside else 'PASS',
            outside_steps=case_outside)
        resolved = resolve_effective_constraints(task, physical_constraints=physical_constraints,
                                                 constraint_registry=constraint_registry)
        hard, soft = resolved['hard'], resolved['soft']
        def bounds(rules):
            return [i for i, v in enumerate(values)
                    if (rules['lower_bound'] is not None and v < rules['lower_bound'])
                    or (rules['upper_bound'] is not None and v > rules['upper_bound'])]
        def ramps(rules):
            return [i for i in range(1, len(values)) if rules['max_step_ramp'] is not None
                    and abs(values[i] - values[i-1]) > rules['max_step_ramp']]
        bound_violations, ramp_violations = bounds(hard), ramps(hard)
        soft_bound_violations = [i for i in bounds(soft) if i not in bound_violations]
        soft_ramp_violations = ramps(soft)
        negative = ([i for i, v in enumerate(values) if v < 0]
                    if not resolved['allow_negative'] and hard['lower_bound'] is None
                    and soft['lower_bound'] is None and min(observed) >= 0 else [])
        gates = []
        for context_id, item in enumerate(task.get('contexts', [])):
            if context_category(item) != 'covariate' or extract_numeric_series(item) is None:
                continue
            past = align_context_to_window(task, item, 'history')['values']
            future = align_context_to_window(task, item, 'forecast')['values']
            known = [v for v in past + future if finite(v)]
            if not known or any(v not in (0, 1) for v in known):
                continue
            zero_targets = [y for y, cov in zip(history, past) if y is not None and cov == 0]
            # Both named and data-discovered gates require observed zero-target support.
            named = bool(re.search(r'open|operat|gate|business|closed', item['name'], re.I))
            if not (named or any(v == 0 for v in future)):
                continue
            if len(zero_targets) >= 3 and all(y == 0 for y in zero_targets):
                steps = [i for i, (v, cov) in enumerate(zip(values, future)) if cov == 0 and v > 0]
                if steps:
                    gates.append(dict(context_id=context_id, steps=steps))
        hard_names = {name.lower() for name in hard['zero_gate_context_names']}
        hard_zero_gates = [g for g in gates if task['contexts'][g['context_id']].get('name', '').lower() in hard_names]
        failed = bool(bound_violations or ramp_violations or hard_zero_gates)
        reasons = ['physical_constraint_violation'] if failed else []
        if negative:
            reasons.append('negative_forecast_on_historically_nonnegative_series')
        if gates:
            reasons.append('uncovered_zero_gate')
        checks['hard_gate_check'] = dict(status='FAIL' if failed else 'WARN' if negative or gates or soft_bound_violations or soft_ramp_violations else 'PASS',
                                         warnings=reasons, negative_steps=negative, zero_gates=gates,
                                         bound_violations=bound_violations, ramp_violations=ramp_violations,
                                         soft_bound_violations=soft_bound_violations, soft_ramp_violations=soft_ramp_violations,
                                         hard_zero_gates=hard_zero_gates, applied_constraint_ids=resolved['applied_constraint_ids'])
        jump = abs(values[0] - observed[-1]) / scale
        base_jump = abs(base[0] - observed[-1]) / scale
        max_step = max((abs(b - a) for a, b in zip(values, values[1:])), default=0.)
        base_step = max((abs(b - a) for a, b in zip(base, base[1:])), default=0.)
        spike = max_step / max(base_step, scale * .1)
        checks['continuity_check'] = dict(status='WARN' if jump > max(3., base_jump * 2) or spike > 3 else 'PASS',
                                           history_scale=scale, normalized_origin_jump=jump,
                                           c0_normalized_origin_jump=base_jump, smoothness_spike_ratio=spike)
        status = ('FAIL' if any(c['status'] == 'FAIL' for c in checks.values()) else
                  'WARN' if any(c['status'] == 'WARN' for c in checks.values()) else 'PASS')
        warnings = [name for name, check in checks.items() if check['status'] in ('WARN', 'FAIL')]
        warnings.extend(reason for check in checks.values() for reason in check.get('warnings', []))
        report = dict(candidate_id=cid, compare_with=compare_id, status=status, checks=checks,
                      warnings=warnings, diff_vs_compare=_diff(values, compare.values))
        workbench.record_verification(cid, report)
        return _bounded(report)

    return verify_forecast


def make_commit_forecast_tool(workbench, *, require_verified=True):
    schema = _schema('commit_forecast')

    def commit_forecast(args):
        validate(args, schema)
        cid = args['selected_candidate_id']
        if require_verified and cid != 'C0':
            cand = workbench.get(cid)
            require(cand.kind != 'reference', 'reference_candidate_cannot_be_committed_directly')
            require(cand.verify_report is not None, 'simulated_candidate_must_be_verified_before_commit')
            require(cand.verify_report.get('status') != 'FAIL', 'failed_verification_candidate_cannot_be_committed')
        return workbench.commit(cid, args['decision_summary'])

    return commit_forecast
