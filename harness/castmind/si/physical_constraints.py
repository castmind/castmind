"""Reviewed physical rules, separate from the frozen forecasting protocol."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
import re


@dataclass
class PhysicalConstraintSpec:
    constraint_id: str
    domain: str = 'general'
    dataset: str = ''
    target_name: str = ''
    rules: dict = field(default_factory=dict)
    severity: str = 'soft'
    source: str = 'llm_compiler'
    evidence: str = ''
    kb_citation: str | None = None
    historical_checked: int = 0
    historical_violations: int = 0
    historical_violation_rate: float = 0.0
    status: str = 'draft'
    approver: str | None = None
    approval_mode: str | None = None
    version: int = 1

    def __post_init__(self):
        r = self.rules
        allowed = {'nonnegative', 'allow_negative', 'lower_bound', 'upper_bound',
                   'max_step_ramp', 'zero_gate_context_names'}
        if not isinstance(r, dict) or set(r) - allowed:
            raise ValueError('invalid_constraint_rules')
        for key in ('lower_bound', 'upper_bound', 'max_step_ramp'):
            if key in r and (isinstance(r[key], bool) or not isinstance(r[key], (int, float))
                             or not math.isfinite(r[key])):
                raise ValueError('invalid_' + key)
        for key in ('nonnegative', 'allow_negative'):
            if key in r and not isinstance(r[key], bool):
                raise ValueError('invalid_' + key)
        if 'lower_bound' in r and 'upper_bound' in r and r['lower_bound'] > r['upper_bound']:
            raise ValueError('inverted_bounds')
        if 'max_step_ramp' in r and r['max_step_ramp'] <= 0:
            raise ValueError('invalid_max_step_ramp')
        if r.get('nonnegative') and r.get('allow_negative'):
            raise ValueError('conflicting_negative_rules')
        if 'zero_gate_context_names' in r and (not isinstance(r['zero_gate_context_names'], list)
                or any(not isinstance(s, str) or not s.strip() for s in r['zero_gate_context_names'])):
            raise ValueError('invalid_zero_gate_context_names')
        if self.severity not in ('hard', 'soft') or self.status not in ('draft', 'verified', 'approved', 'demoted', 'retired'):
            raise ValueError('invalid_constraint_state')
        if self.source not in ('task_constraints', 'external_kb', 'si_experience', 'llm_compiler', 'human'):
            raise ValueError('invalid_constraint_source')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, raw):
        return cls(**deepcopy(raw))


def extract_task_explicit_constraints(task):
    explicit = task.get('physical_constraints')
    rules = deepcopy(explicit) if isinstance(explicit, dict) else {}
    for c in task.get('contexts', []):
        if str(c.get('name', '')).strip().lower() != 'constraints' and str(c.get('kind', '')).strip().lower() != 'constraint':
            continue
        text = str(c.get('text', c.get('content', c.get('value', ''))))
        if ('allow_negative' not in rules
                and not re.search(r'can be negative|may be negative|not non-?negative', text, re.I)
                and re.search(r'non-?negative|cannot be negative|must be >=\s*0|never negative|at least 0\b', text, re.I)):
            rules['nonnegative'] = True
    return rules


def _counts(rules, series):
    if isinstance(series, dict):
        series = series.values()
    checked = violations = 0
    previous = None
    lower = rules.get('lower_bound')
    if rules.get('nonnegative'):
        lower = max(0., lower) if lower is not None else 0.
    for value in series:
        if isinstance(value, (dict, list, tuple)):
            n, v = _counts(rules, value)
            checked += n
            violations += v
            previous = None
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            checked += 1
            violations += int((lower is not None and value < lower)
                              or ('upper_bound' in rules and value > rules['upper_bound'])
                              or (previous is not None and 'max_step_ramp' in rules
                                  and abs(value - previous) > rules['max_step_ramp']))
            previous = value
        else:
            previous = None
    return checked, violations


class PhysicalConstraintRegistry:
    def __init__(self):
        self.specs = {}

    def verify_against_history(self, spec, historical_series):
        checked, violations = _counts(spec.rules, historical_series)
        spec.historical_checked = checked
        spec.historical_violations = violations
        spec.historical_violation_rate = violations / checked if checked else 0.
        return checked, violations

    def _enqueue(self, spec, queue, impact=1.0):
        if queue is not None:
            queue.add_or_update(f'constraint:{spec.constraint_id}', impact, meta={
                k: getattr(spec, k) for k in ('constraint_id', 'domain', 'dataset', 'severity', 'status')})

    def propose(self, spec, *, historical_series=None, priority_queue=None, impact_score=1.0):
        spec = PhysicalConstraintSpec.from_dict(spec.to_dict() if isinstance(spec, PhysicalConstraintSpec) else spec)
        if historical_series is not None:
            self.verify_against_history(spec, historical_series)
            if spec.severity == 'hard' and spec.historical_violations:
                spec.severity, spec.status = 'soft', 'demoted'
            elif spec.historical_checked and not spec.historical_violations:
                spec.status = 'verified'
        self.specs[spec.constraint_id] = spec
        self._enqueue(spec, priority_queue, impact_score)
        return deepcopy(spec)

    def approve(self, constraint_id, *, approver, approval_mode='llm_review'):
        if approval_mode not in ('llm_review', 'human') or not isinstance(approver, str) or not approver.strip():
            raise ValueError('invalid_approval')
        if constraint_id not in self.specs:
            raise ValueError('unknown_constraint')
        spec = self.specs[constraint_id]
        if spec.severity == 'hard':
            # Hard FAIL rules can NEVER be self-approved by an LLM; human approval is mandatory.
            if approval_mode != 'human':
                raise ValueError('hard_constraint_requires_human_approval')
            if spec.historical_violations:
                raise ValueError('hard_constraint_has_historical_violations')
        elif spec.historical_violations and approval_mode != 'human' and any(
                k in spec.rules for k in ('nonnegative', 'lower_bound', 'upper_bound', 'max_step_ramp')):
            raise ValueError('constraint_has_historical_violations')
        spec.status, spec.approver, spec.approval_mode = 'approved', approver, approval_mode
        return deepcopy(spec)

    def define_human_hard_constraint(self, constraint_id, *, rules, approver, domain='general',
                                     dataset='', target_name='', evidence='', kb_citation=None,
                                     historical_series=None, priority_queue=None):
        """Directly author and activate a human-defined hard (FAIL) physical constraint."""
        spec = PhysicalConstraintSpec(
            constraint_id=constraint_id, domain=domain, dataset=dataset, target_name=target_name,
            rules=rules, severity='hard', source='human', evidence=evidence, kb_citation=kb_citation,
        )
        proposed = self.propose(spec, historical_series=historical_series, priority_queue=priority_queue)
        if proposed.severity != 'hard':
            raise ValueError('hard_constraint_has_historical_violations')
        return self.approve(constraint_id, approver=approver, approval_mode='human')

    def record_live_outcome(self, domain, dataset, actual_values, *, priority_queue=None):
        demoted = []
        actual_values = list(actual_values)
        for spec in self.specs.values():
            if (spec.status == 'approved' and spec.severity == 'hard'
                    and spec.domain in ('general', domain)
                    and (not spec.dataset or spec.dataset == dataset)):
                if _counts(spec.rules, actual_values)[1]:
                    spec.severity, spec.status = 'soft', 'demoted'
                    spec.historical_violations += 1
                    spec.version += 1
                    self._enqueue(spec, priority_queue)
                    demoted.append(spec.constraint_id)
        return demoted

    def compile_from_knowledge(self, domain, dataset, knowledge_store, *, compiler_fn, query=None,
                               historical_series=None, priority_queue=None):
        passages = knowledge_store.query(query or f'{domain} {dataset} physical constraints bounds',
                                        domain_hint=domain, dataset_hint=dataset) if knowledge_store is not None else []
        result = []
        for draft in compiler_fn(domain=domain, dataset=dataset, kb_passages=passages):
            draft = deepcopy(draft)
            if isinstance(draft, dict):
                draft['status'] = 'draft'
            else:
                draft.status = 'draft'
            result.append(self.propose(draft, historical_series=historical_series, priority_queue=priority_queue))
        return result

    def resolve(self, task, *, override_constraints=None):
        buckets = {'hard': {}, 'soft': {}}
        allow_negative = False
        ids = []
        matches = [s for s in self.specs.values() if s.status == 'approved'
                   and s.domain in ('general', task.get('domain', 'general'))
                   and (not s.dataset or s.dataset == task.get('dataset', ''))
                   and (not s.target_name or s.target_name.lower() in str(task.get('target_name', task.get('history', {}).get('name', ''))).lower())]
        matches.sort(key=lambda s: (bool(s.dataset), s.domain != 'general', bool(s.target_name)))
        layers = [(s.rules, s.severity, s.constraint_id) for s in matches]
        layers += [(extract_task_explicit_constraints(task), 'hard', None), (override_constraints or {}, 'hard', None)]
        for rules, severity, cid in layers:
            PhysicalConstraintSpec('validation', rules=rules)
            if cid:
                ids.append(cid)
            if 'allow_negative' in rules:
                allow_negative = rules['allow_negative']
                if allow_negative:
                    for bucket in buckets.values():
                        bucket.pop('nonnegative', None)
            if rules.get('nonnegative'):
                allow_negative = False
            buckets[severity].update(rules)
        for severity, bucket in buckets.items():
            lower = bucket.get('lower_bound')
            if bucket.get('nonnegative'):
                lower = max(0., lower) if lower is not None else 0.
            buckets[severity] = dict(lower_bound=lower, upper_bound=bucket.get('upper_bound'),
                                     max_step_ramp=bucket.get('max_step_ramp'))
            if severity == 'hard':
                buckets[severity]['zero_gate_context_names'] = bucket.get('zero_gate_context_names', [])
        return dict(**buckets, allow_negative=allow_negative, applied_constraint_ids=ids)

    def to_dict(self):
        return {'specs': {key: spec.to_dict() for key, spec in self.specs.items()}}

    @classmethod
    def from_dict(cls, raw):
        registry = cls()
        registry.specs = {key: PhysicalConstraintSpec.from_dict(value) for key, value in raw.get('specs', {}).items()}
        return registry

    def __eq__(self, other):
        return isinstance(other, PhysicalConstraintRegistry) and self.to_dict() == other.to_dict()


def resolve_effective_constraints(task, *, physical_constraints=None, constraint_registry=None):
    registry = constraint_registry if constraint_registry is not None else PhysicalConstraintRegistry()
    return registry.resolve(task, override_constraints=physical_constraints)
