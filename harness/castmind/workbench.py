"""Deterministic forecast candidates, operations, verification, and selection."""
import copy
from dataclasses import dataclass, field
import operator
from statistics import fmean
from typing import Literal

from castmind.context_tools import align_context_to_window, context_category, extract_numeric_series
from castmind.schema_codec import array, finite, require, string, validate
from .contract import FORECAST_OP_SCHEMA
from .prior_anchor import AnchorResult, validate_forecast, validate_quantiles


@dataclass
class CandidateRecord:
    candidate_id: str
    kind: Literal['anchor', 'reference', 'simulated', 'counterfactual']
    values: list[float]
    parent_id: str | None = None
    quantiles: dict | None = None
    operations: list = field(default_factory=list)
    resolved_indices: list[int] = field(default_factory=list)
    hypothesis: str = ''
    provenance: dict = field(default_factory=dict)
    verify_report: dict | None = None
    step_index: int = 0


def _diff(values, baseline, quantiles=None):
    """Relative disagreement is mean absolute change / mean absolute baseline, in percent."""
    diffs = [abs(a - b) for a, b in zip(values, baseline, strict=True)]
    result = dict(mean_abs_diff=fmean(diffs), max_abs_diff=max(diffs),
                  max_diff_step=diffs.index(max(diffs)),
                  rel_mean_diff_pct=100 * fmean(diffs) / max(fmean(abs(v) for v in baseline), 1e-12))
    if quantiles is not None:
        result['steps_outside_c0_q10_q90'] = [i for i, v in enumerate(values)
                                            if not quantiles['q10'][i] <= v <= quantiles['q90'][i]]
    return result


class ForecastWorkbench:
    def __init__(self, task, anchor_result):
        self.task = copy.deepcopy(task)
        self.horizon = len(task['axis']['forecast'])
        require(self.horizon > 0, 'empty_forecast_horizon')
        raw = vars(anchor_result) if isinstance(anchor_result, AnchorResult) else anchor_result
        values = validate_forecast(raw['values'], self.horizon)
        quantiles = validate_quantiles(raw['quantiles'], self.horizon)
        require(values == quantiles['q50'], 'C0_values_must_equal_q50')
        self._candidates = {'C0': CandidateRecord(
            'C0', 'anchor', values,
            provenance=dict(copy.deepcopy(raw.get('provenance', {})),
                            anchor_model=raw.get('anchor_model', 'chronos3_base')), quantiles=quantiles)}
        self.anchor_context_coverage = copy.deepcopy(raw.get('context_coverage', {}))
        self._reference_count = 0
        self._simulation_count = 0
        self._commit = None

    def snapshot(self):
        return copy.deepcopy((self._candidates, self._reference_count,
                              self._simulation_count, self._commit))

    def restore(self, snap):
        (self._candidates, self._reference_count,
         self._simulation_count, self._commit) = copy.deepcopy(snap)

    @property
    def candidates(self):
        return copy.deepcopy(self._candidates)

    def _get(self, candidate_id):
        require(candidate_id in self._candidates, f'unknown_candidate:{candidate_id}')
        return self._candidates[candidate_id]

    def get(self, candidate_id):
        return copy.deepcopy(self._get(candidate_id))

    @property
    def committed(self):
        return self._commit is not None

    @property
    def anchor_model(self):
        return self._get('C0').provenance.get('anchor_model', 'chronos3_base')

    @property
    def c0(self):
        return self._get('C0').values[:]

    def _vs_anchor(self, values):
        anchor = self._get('C0')
        return _diff(values, anchor.values, anchor.quantiles)

    def register_reference(self, model_name, values, provenance, reason):
        validate(model_name, string())
        validate(reason, string(4096))
        require(isinstance(provenance, dict), 'reference_provenance_object_required')
        values = validate_forecast(values, self.horizon)
        disagreement = self._vs_anchor(values)
        self._reference_count += 1
        cid = f'C_ref{self._reference_count}'
        self._candidates[cid] = CandidateRecord(
            cid, 'reference', values, hypothesis=reason,
            provenance=dict(copy.deepcopy(provenance), model_name=model_name, reason=reason))
        return dict(candidate_id=cid, values=values[:], disagreement_vs_C0=copy.deepcopy(disagreement))

    def _index(self, value):
        require(type(value) is int and 0 <= value < self.horizon, 'forecast_index_out_of_bounds')
        return value

    def _resolve(self, op):
        selectors = set(op) & {'spans', 'indices', 'condition'}
        scope = op.get('scope')
        if scope is None:
            scope = next(iter(selectors)) if len(selectors) == 1 else 'global'
        require(selectors == (set() if scope == 'global' else {scope}), 'scope_selector_mismatch')
        if scope == 'global':
            return list(range(self.horizon))
        if scope == 'indices':
            return sorted({self._index(i) for i in op['indices']})
        if scope == 'spans':
            indices = set()
            for start, end in op['spans']:
                self._index(start)
                self._index(end)
                require(start <= end, 'reversed_span')
                indices.update(range(start, end + 1))
            return sorted(indices)
        condition = op['condition']
        cid = condition['context_id']
        require(0 <= cid < len(self.task.get('contexts', [])), 'context_id_out_of_bounds')
        item = self.task['contexts'][cid]
        require(context_category(item) == 'covariate' and extract_numeric_series(item) is not None,
                'condition_requires_numeric_covariate')
        aligned = align_context_to_window(self.task, item, 'forecast')['values']
        compare = {'==': operator.eq, '!=': operator.ne, '<': operator.lt, '<=': operator.le,
                   '>': operator.gt, '>=': operator.ge}[condition['operator']]
        return [i for i, v in enumerate(aligned) if finite(v) and compare(v, condition['threshold'])]

    def _apply(self, values, op, indices):
        name = op['op']
        required = {
            'set_zero': (), 'set_value': ('value',), 'scale': ('factor',), 'shift': ('delta',),
            'ramp': (), 'impulse_response': ('start_step', 'peak_step', 'end_step', 'amplitude'),
            'apply_case_residual': ('residual_profile',),
            'blend_candidates': ('other_candidate_id', 'weight'), 'patch_points': ('points',),
        }[name]
        require(all(key in op for key in required), f'missing_{name}_arguments')
        allowed = {'op', 'scope', 'spans', 'indices', 'condition'} | set(required)
        if name == 'ramp':
            allowed |= {'start_factor', 'end_factor', 'start_delta', 'end_delta', 'start_step', 'end_step'}
        elif name == 'apply_case_residual':
            allowed |= {'factor', 'start_step'}
        require(set(op) <= allowed, f'irrelevant_{name}_arguments')
        if name == 'ramp':
            factor_pair = {'start_factor', 'end_factor'}
            delta_pair = {'start_delta', 'end_delta'}
            present = set(op)
            require((present & (factor_pair | delta_pair)) in (factor_pair, delta_pair),
                    'ramp_requires_one_endpoint_pair')
            require(('start_step' in op) == ('end_step' in op), 'ramp_interval_pair_required')
            start = op.get('start_step', indices[0] if indices else 0)
            end = op.get('end_step', indices[-1] if indices else self.horizon - 1)
            self._index(start)
            self._index(end)
            require(start <= end, 'reversed_ramp_interval')
            indices = [i for i in indices if start <= i <= end]
        elif name == 'impulse_response':
            start, peak, end = (self._index(op[key]) for key in ('start_step', 'peak_step', 'end_step'))
            require(start <= peak <= end, 'invalid_impulse_interval')
            indices = [i for i in indices if start <= i <= end]
        elif name == 'patch_points':
            points = {}
            for point in op['points']:
                step = self._index(point['step'])
                require(step not in points, 'duplicate_patch_step')
                points[step] = point['value']
            require(set(points) <= set(indices), 'patch_step_outside_scope')
            indices = sorted(points)
        elif name == 'apply_case_residual':
            profile = op['residual_profile']
            start = self._index(op.get('start_step', 0))
            require(start + len(profile) <= self.horizon, 'residual_profile_out_of_bounds')
            indices = [i for i in indices if start <= i < start + len(profile)]
        elif name == 'blend_candidates':
            other = self._get(op['other_candidate_id']).values
        for position, i in enumerate(indices):
            if name == 'set_zero':
                values[i] = 0.0
            elif name == 'set_value':
                values[i] = op['value']
            elif name == 'scale':
                values[i] *= op['factor']
            elif name == 'shift':
                values[i] += op['delta']
            elif name == 'ramp':
                if 'start_step' in op:
                    fraction = (i - start) / (end - start) if end > start else 0.0
                else:
                    fraction = position / (len(indices) - 1) if len(indices) > 1 else 0.0
                factor = op.get('start_factor', 1) + fraction * (op.get('end_factor', 1) - op.get('start_factor', 1))
                delta = op.get('start_delta', 0) + fraction * (op.get('end_delta', 0) - op.get('start_delta', 0))
                values[i] = values[i] * factor + delta
            elif name == 'impulse_response':
                # A triangular response is zero at interval boundaries and reaches amplitude at peak.
                weight = (1.0 if i == peak else (i - start) / (peak - start) if i < peak
                          else (end - i) / (end - peak))
                values[i] += op['amplitude'] * weight
            elif name == 'apply_case_residual':
                values[i] += op.get('factor', 1.0) * profile[i - start]
            elif name == 'blend_candidates':
                values[i] = (1 - op['weight']) * values[i] + op['weight'] * other[i]
            elif name == 'patch_points':
                values[i] = points[i]
        return indices

    def simulate(self, base_candidate_id, operations, hypothesis, counterfactual=False, step_index=0):
        validate(operations, array(FORECAST_OP_SCHEMA, 1, 6))
        validate(hypothesis, string(4096))
        require(type(counterfactual) is bool, 'counterfactual_boolean_required')
        require(type(step_index) is int and step_index >= 0, 'invalid_step_index')
        base = self._get(base_candidate_id)
        values = base.values[:]
        resolved = set()
        for op in operations:
            indices = self._apply(values, op, self._resolve(op))
            values = validate_forecast(values, self.horizon)
            resolved.update(indices)
        resolved = sorted(resolved)
        diff_base, diff_anchor = _diff(values, base.values), self._vs_anchor(values)
        self._simulation_count += 1
        cid = f'C{self._simulation_count}' + ('_cf' if counterfactual else '')
        self._candidates[cid] = CandidateRecord(
            cid, 'counterfactual' if counterfactual else 'simulated', values[:],
            parent_id=base_candidate_id, hypothesis=hypothesis, step_index=step_index,
            operations=copy.deepcopy(operations), resolved_indices=resolved[:])
        return dict(candidate_id=cid, parent_id=base_candidate_id,
                    kind=self._candidates[cid].kind, values=values,
                    resolved_indices=resolved, diff_vs_base=diff_base,
                    diff_vs_C0=diff_anchor, hypothesis=hypothesis)

    def record_verification(self, candidate_id, report):
        require(isinstance(report, dict), 'verification_report_object_required')
        self._get(candidate_id).verify_report = copy.deepcopy(report)
        return dict(candidate_id=candidate_id, verify_report=copy.deepcopy(report))

    def commit(self, selected_candidate_id, decision_summary):
        validate(decision_summary, string(4096))
        selected = self._get(selected_candidate_id)
        require(selected.kind != 'reference', 'reference_candidate_cannot_be_committed_directly')
        lineage, node = [], selected
        while node is not None:
            lineage.append(node.candidate_id)
            node = self._get(node.parent_id) if node.parent_id is not None else None
        lineage.reverse()
        result = dict(selected_candidate_id=selected_candidate_id, decision_summary=decision_summary,
                      values=selected.values[:], lineage_ids=lineage,
                      operations_chain=[copy.deepcopy(op) for cid in lineage
                                        for op in self._get(cid).operations])
        require(self._commit is None or self._commit == result, 'forecast_already_committed')
        self._commit = copy.deepcopy(result)
        return result

    def summary_table(self):
        return [dict(candidate_id=c.candidate_id, parent_id=c.parent_id, kind=c.kind,
                     step_index=c.step_index, min=min(c.values), max=max(c.values),
                     mean=fmean(c.values), verified=c.verify_report is not None,
                     disagreement_vs_C0=self._vs_anchor(c.values))
                for c in self._candidates.values()]
