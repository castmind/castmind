"""Serializable, scoped living-wiki knowledge and revision utilities."""
from __future__ import annotations

import copy
import json
import operator
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def evaluate_predicates(predicates: dict | None, features: dict) -> bool:
    comparisons = {'gt': operator.gt, 'gte': operator.ge,
                   'lt': operator.lt, 'lte': operator.le}
    for key, cond in (predicates or {}).items():
        if key not in features:
            return False
        val = features[key]
        if not isinstance(cond, dict):
            if val != cond:
                return False
            continue
        for op, expected in cond.items():
            if op in comparisons:
                if val is None or isinstance(val, bool):
                    return False
                try:
                    passed = comparisons[op](val, expected)
                except TypeError:
                    return False
            elif op == 'eq':
                passed = val == expected
            elif op == 'ne':
                passed = val != expected
            elif op == 'in':
                passed = val in expected
            elif op == 'not_in':
                passed = val not in expected
            else:
                raise ValueError(f'unknown predicate operator: {op}')
            if not passed:
                return False
    return True


def resolve_context_filter(raw_filter: dict | None, task_features: dict) -> dict:
    resolved = {}
    for key, value in (raw_filter or {}).items():
        if isinstance(value, str) and value.startswith('@same:'):
            feature = value[len('@same:'):].strip()
            if feature not in task_features:
                continue
            value = task_features[feature]
        resolved[key] = value
    return resolved


class _Record:
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, raw):
        names = {f.name for f in fields(cls)}
        return cls(**copy.deepcopy({k: v for k, v in raw.items() if k in names}))

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()


@dataclass(eq=False)
class BlindSpotEntry(_Record):
    regime: str
    trigger_predicates: dict = field(default_factory=dict)
    typical_direction: str = 'mixed'
    magnitude_note: str = ''
    recommended_angle: str = 'search_local_segment'
    caveat: str = ''
    quant_hint: dict | None = None

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if 'recommended_angle' not in d and 'recommended_tool' in d:
            d['recommended_angle'] = d['recommended_tool']
        return super().from_dict(d)


@dataclass(eq=False)
class DomainWiki(_Record):
    domain: str
    anchor_model: str = 'chronos3_base'
    anchor_strengths: list[str] = field(default_factory=list)
    blind_spots: list[BlindSpotEntry] = field(default_factory=list)
    abstain_regimes: list[str] = field(default_factory=list)
    retrieval_principles: list[str] = field(default_factory=list)
    notes: str = ''

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if 'anchor_strengths' not in d and 'chronos2_strengths' in d:
            d['anchor_strengths'] = d['chronos2_strengths']
        d['blind_spots'] = [copy.deepcopy(b) if isinstance(b, BlindSpotEntry)
                            else BlindSpotEntry.from_dict(b)
                            for b in d.get('blind_spots', [])]
        return super().from_dict(d)


@dataclass(eq=False)
class PlaybookSkill(_Record):
    skill_id: str
    name: str
    scope: str = 'domain'
    domain: str = 'general'
    dataset: str = ''
    trigger_predicates: dict = field(default_factory=dict)
    doubt_hypothesis: str = ''
    opening_angle: str = 'search_local_segment'
    opening_args: dict = field(default_factory=dict)
    followup_rules: list[str] = field(default_factory=list)
    delivery_directive: str = 'case_and_stat'
    stop_condition: str = ''
    priority_score: float = 0.0
    status: str = 'active'
    is_meta_skill: bool = False

    def __post_init__(self):
        if self.scope not in ('universal', 'domain', 'dataset'):
            raise ValueError(f'invalid skill scope: {self.scope}')
        if self.status not in ('active', 'trial', 'retired'):
            raise ValueError(f'invalid skill status: {self.status}')

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if 'opening_angle' not in d and 'opening_tool' in d:
            d['opening_angle'] = d['opening_tool']
        return super().from_dict(d)


@dataclass(eq=False)
class CaseQualityEntry(_Record):
    case_id: str
    times_cited: int = 0
    times_helped: int = 0
    times_misled: int = 0
    times_neutral: int = 0
    quality_weight: float = 1.0
    role_note: str = ''
    event_tags: list[str] = field(default_factory=list)

    @property
    def is_excluded(self) -> bool:
        return self.quality_weight <= 0.15


@dataclass(eq=False)
class WikiRevisionProposal(_Record):
    proposal_id: str
    parent_wiki_version: str
    rationale: str = ''
    domain_wiki_patch: dict | None = None
    skill_action: str = 'none'
    target_skill_id: str | None = None
    skill_payload: PlaybookSkill | None = None
    case_purification: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if isinstance(d.get('skill_payload'), dict):
            d['skill_payload'] = PlaybookSkill.from_dict(d['skill_payload'])
        return super().from_dict(d)


from .physical_constraints import PhysicalConstraintRegistry


class LivingWikiStore:
    def __init__(self, domain: str = 'general', *,
                 anchor_model: str = 'chronos3_base',
                 domain_wiki: DomainWiki | None = None):
        self.domain = domain
        self.anchor_model = anchor_model
        self.version_num = 0
        self.version_id = f'{domain}_lw_v0'
        self.domain_wiki = domain_wiki or DomainWiki(domain=domain, anchor_model=anchor_model)
        self.physical_constraints = PhysicalConstraintRegistry()
        self.skills: dict[str, PlaybookSkill] = {}
        self.case_ledger: dict[str, CaseQualityEntry] = {}
        self.release_log: list[dict] = []

    def active_skills(self) -> list[PlaybookSkill]:
        return sorted((s for s in self.skills.values() if s.status in ('active', 'trial')),
                      key=lambda s: (-s.priority_score, s.skill_id))

    def match_skills(self, runtime_features: dict, *, domain: str = '',
                     dataset: str = '') -> list[PlaybookSkill]:
        matched = []
        for skill in self.active_skills():
            if skill.scope == 'dataset' and (
                not skill.dataset or skill.dataset != (dataset or runtime_features.get('dataset', ''))
            ):
                continue
            if skill.scope == 'domain' and skill.domain not in (
                'general', domain or runtime_features.get('domain', self.domain)
            ):
                continue
            if evaluate_predicates(skill.trigger_predicates, runtime_features):
                matched.append(skill)
        return matched

    def match_blind_spots(self, runtime_features: dict) -> list[BlindSpotEntry]:
        return [b for b in self.domain_wiki.blind_spots
                if evaluate_predicates(b.trigger_predicates, runtime_features)]

    def get_case_quality(self, case_id: str) -> CaseQualityEntry:
        if case_id not in self.case_ledger:
            self.case_ledger[case_id] = CaseQualityEntry(case_id)
        return self.case_ledger[case_id]

    def case_weight(self, case_id: str) -> float:
        entry = self.case_ledger.get(case_id)
        return 1.0 if entry is None else (0.0 if entry.is_excluded else entry.quality_weight)

    def record_case_outcome(self, case_id: str, mae_gain: float, *,
                            threshold: float = 1e-6) -> CaseQualityEntry:
        entry = self.get_case_quality(case_id)
        entry.times_cited += 1
        if mae_gain > threshold:
            entry.times_helped += 1
        elif mae_gain < -threshold:
            entry.times_misled += 1
        else:
            entry.times_neutral += 1
        entry.quality_weight = round(
            0.15 + 1.25 * (entry.times_helped + 1.0)
            / (entry.times_helped + entry.times_misled + 2.0), 4)
        if (entry.times_cited >= 4
                and entry.times_misled / max(1, entry.times_helped + entry.times_misled) >= 0.70
                and mae_gain < -threshold):
            entry.quality_weight = 0.1
        return entry

    def apply_revision(self, proposal: WikiRevisionProposal,
                       audit_meta: dict | None = None) -> bool:
        if proposal.parent_wiki_version != self.version_id:
            raise ValueError('stale_wiki_proposal')
        # Stage changes so malformed proposals never leave a partial revision.
        updated = copy.deepcopy(self)
        patch = proposal.domain_wiki_patch or {}
        for key, attr in (('add_strengths', 'anchor_strengths'),
                          ('add_blind_spots', 'blind_spots'),
                          ('add_abstain_regimes', 'abstain_regimes'),
                          ('add_retrieval_principles', 'retrieval_principles')):
            destination = getattr(updated.domain_wiki, attr)
            for item in patch.get(key, []):
                if attr == 'blind_spots' and isinstance(item, dict):
                    item = BlindSpotEntry.from_dict(item)
                if item not in destination:
                    destination.append(copy.deepcopy(item))
        if 'notes' in patch:
            updated.domain_wiki.notes = patch['notes']
        action = proposal.skill_action
        if action in ('add_skill', 'update_skill'):
            if proposal.skill_payload is None:
                raise ValueError('skill_payload_required')
            skill = copy.deepcopy(proposal.skill_payload)
            target = proposal.target_skill_id or skill.skill_id
            if target != skill.skill_id:
                raise ValueError('skill_id_mismatch')
            updated.skills[target] = skill
        elif action == 'retire_skill':
            if proposal.target_skill_id in updated.skills:
                updated.skills[proposal.target_skill_id].status = 'retired'
        elif action != 'none':
            raise ValueError(f'unknown skill action: {action}')
        for purification in proposal.case_purification:
            entry = updated.get_case_quality(purification['case_id'])
            if 'quality_weight' in purification:
                entry.quality_weight = max(0.0, min(1.5, float(purification['quality_weight'])))
            if 'role_note' in purification:
                entry.role_note = purification['role_note']
            for tag in purification.get('add_event_tags', []):
                if tag not in entry.event_tags:
                    entry.event_tags.append(copy.deepcopy(tag))
        if updated == self:
            return False
        updated.version_num += 1
        updated.version_id = f'{self.domain}_lw_v{updated.version_num}'
        updated.release_log.append({
            'proposal_id': proposal.proposal_id,
            'parent_wiki_version': self.version_id,
            'version_id': updated.version_id,
            'rationale': proposal.rationale,
            'audit_meta': copy.deepcopy(audit_meta or {}),
        })
        self.__dict__.update(updated.__dict__)
        return True

    def export_slice(self, *, scopes=None, datasets=None) -> LivingWikiStore:
        """Copy all pages and history, retaining only selected skills.

        Dataset selection restricts dataset-scoped skills; broader skills remain.
        """
        scopes = {scopes} if isinstance(scopes, str) else scopes
        datasets = {datasets} if isinstance(datasets, str) else datasets
        result = copy.deepcopy(self)
        result.skills = {k: s for k, s in result.skills.items()
                         if (scopes is None or s.scope in scopes)
                         and (datasets is None or s.scope != 'dataset' or s.dataset in datasets)}
        return result

    def mount(self, other: LivingWikiStore) -> int:
        """Copy incoming skills and case entries; return changed skill count.

        Incoming IDs replace local entries. Local domain page/version stay local.
        """
        changed = sum(self.skills.get(k) != s for k, s in other.skills.items())
        self.skills.update(copy.deepcopy(other.skills))
        self.case_ledger.update(copy.deepcopy(other.case_ledger))
        return changed

    def to_dict(self):
        return {'domain': self.domain, 'anchor_model': self.anchor_model,
                'version_num': self.version_num, 'version_id': self.version_id,
                'domain_wiki': self.domain_wiki.to_dict(),
                'skills': {k: s.to_dict() for k, s in self.skills.items()},
                'case_ledger': {k: e.to_dict() for k, e in self.case_ledger.items()},
                'release_log': copy.deepcopy(self.release_log),
                'physical_constraints': self.physical_constraints.to_dict()}

    @classmethod
    def from_dict(cls, raw):
        domain = raw.get('domain', 'general')
        anchor = raw.get('anchor_model', 'chronos3_base')
        page = dict(raw.get('domain_wiki') or {})
        page.setdefault('domain', domain)
        page.setdefault('anchor_model', anchor)
        store = cls(domain, anchor_model=anchor, domain_wiki=DomainWiki.from_dict(page))
        store.version_num = raw.get('version_num', 0)
        store.version_id = raw.get('version_id', f'{domain}_lw_v{store.version_num}')
        for attr, record_type, id_field in (
            ('skills', PlaybookSkill, 'skill_id'), ('case_ledger', CaseQualityEntry, 'case_id')
        ):
            entries = raw.get(attr, {})
            if isinstance(entries, list):
                entries = {entry[id_field]: entry for entry in entries}
            setattr(store, attr, {key: record_type.from_dict({id_field: key, **value})
                                  for key, value in entries.items()})
        store.physical_constraints = PhysicalConstraintRegistry.from_dict(raw.get('physical_constraints', {}))
        store.release_log = copy.deepcopy(raw.get('release_log', []))
        return store

    def save_json(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + '\n',
                              encoding='utf-8')

    @classmethod
    def load_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))

    @classmethod
    def from_cast_by_case_snapshot(cls, path, *, anchor_model='chronos3_base'):
        """Load legacy store snapshots (or a standalone legacy domain page)."""
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
        if 'domain_wiki' not in raw:
            raw = {**raw, 'domain_wiki': dict(raw)}
        raw['anchor_model'] = anchor_model
        raw['domain_wiki']['anchor_model'] = anchor_model
        raw.setdefault('domain', raw['domain_wiki'].get('domain', 'general'))
        return cls.from_dict(raw)

    def __eq__(self, other):
        return isinstance(other, LivingWikiStore) and self.to_dict() == other.to_dict()


def check_scoped_skill_coverage(predicates: dict, feature_rows: list[dict], *,
                                min_matched_events: int = 3,
                                max_coverage_ratio: float = 0.75) -> tuple[bool, str, dict]:
    total = len(feature_rows)
    matched = sum(evaluate_predicates(predicates, row) for row in feature_rows)
    ratio = matched / total if total else 0.0
    stats = {'matched': matched, 'total': total, 'coverage_ratio': ratio}
    if matched < min_matched_events:
        return False, 'insufficient_matched_events', stats
    if predicates and total > 0 and ratio > max_coverage_ratio:
        return False, 'coverage_too_broad', stats
    return True, 'ok', stats


class ProposalPriorityQueue:
    """Accumulate impact across batches, decaying older evidence each step."""

    def __init__(self, decay: float = 0.8):
        self.decay = decay
        self.entries: dict[str, dict] = {}

    def add_or_update(self, proposal_key: str, impact_score: float,
                      meta: dict | None = None) -> float:
        entry = self.entries.setdefault(proposal_key, {
            'proposal_key': proposal_key, 'score': 0.0, 'meta': {}})
        entry['score'] += impact_score
        if meta is not None:
            entry['meta'].update(copy.deepcopy(meta))
        return entry['score']

    def decay_step(self) -> None:
        for key, entry in list(self.entries.items()):
            entry['score'] *= self.decay
            if entry['score'] < 1e-6:
                del self.entries[key]

    def top_proposals(self, k: int = 3) -> list[dict]:
        return copy.deepcopy(sorted(self.entries.values(),
                                    key=lambda e: (-e['score'], e['proposal_key']))[:max(0, k)])

    def to_dict(self):
        return {'decay': self.decay, 'entries': copy.deepcopy(self.entries)}

    @classmethod
    def from_dict(cls, raw):
        queue = cls(decay=raw.get('decay', 0.8))
        queue.entries = copy.deepcopy(raw.get('entries', {}))
        return queue

    def __eq__(self, other):
        return isinstance(other, ProposalPriorityQueue) and self.to_dict() == other.to_dict()
