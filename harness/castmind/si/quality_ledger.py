"""Model-specific evidence quality and conservative confidence calibration."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path


@dataclass
class QualityEntry:
    item_id: str
    item_kind: str
    anchor_model: str
    times_cited: int = 0
    times_helped: int = 0
    times_misled: int = 0
    times_neutral: int = 0
    cumulative_gain: float = 0.0
    weight: float = 1.0
    retired: bool = False
    last_updated: str = ''
    notes: list[str] = field(default_factory=list)


def _win_rate(entry):
    return (entry.times_helped + 1.5) / (
        entry.times_helped + entry.times_misled + 3.0
    )


def _unit_interval(value, name):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be finite and in [0, 1]')
    return float(value)


class QualityLedger:
    def __init__(self):
        self._entries = {}

    def record_outcome(self, item_id, item_kind, anchor_model, mae_gain, *,
                       threshold=1e-6, note=None):
        if item_kind not in ('case', 'reasoning_card', 'agentic_card'):
            raise ValueError('invalid item_kind')
        if not math.isfinite(mae_gain):
            raise ValueError('mae_gain must be finite')
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError('threshold must be finite and nonnegative')
        if note is not None and not isinstance(note, str):
            raise ValueError('note must be a string')
        key = (item_id, anchor_model)
        entry = self._entries.get(key)
        if entry is None:
            entry = QualityEntry(item_id, item_kind, anchor_model)
            self._entries[key] = entry
        elif entry.item_kind != item_kind:
            raise ValueError('item_kind differs from the existing entry')
        entry.times_cited += 1
        if mae_gain > threshold:
            entry.times_helped += 1
        elif mae_gain < -threshold:
            entry.times_misled += 1
        else:
            entry.times_neutral += 1
        entry.cumulative_gain += mae_gain
        entry.weight = round(0.1 + 1.4 * _win_rate(entry), 4)
        if (entry.times_cited >= 4
                and entry.times_misled / max(
                    1, entry.times_helped + entry.times_misled) >= 0.70
                and entry.cumulative_gain < 0):
            entry.retired = True
        entry.last_updated = datetime.now(timezone.utc).isoformat()
        if note is not None:
            entry.notes.append(note)
        return entry

    def get(self, item_id, anchor_model=None) -> QualityEntry | None:
        """Without a model, return the most recently updated matching entry."""
        if anchor_model is not None:
            return self._entries.get((item_id, anchor_model))
        return max((entry for entry in self._entries.values()
                    if entry.item_id == item_id),
                   key=lambda entry: entry.last_updated, default=None)

    def effective_weight(self, item_id, anchor_model=None) -> float:
        entry = self.get(item_id, anchor_model)
        return 1.0 if entry is None else (0.0 if entry.retired else entry.weight)

    def is_retired(self, item_id, anchor_model=None) -> bool:
        entry = self.get(item_id, anchor_model)
        return entry is not None and entry.retired

    def calibrate_confidence(self, base_score, item_ids, *, anchor_model=None,
                             independent_events=1, sign_agreement=None) -> dict:
        base_score = _unit_interval(base_score, 'base_score')
        if (not isinstance(independent_events, int)
                or isinstance(independent_events, bool) or independent_events < 0):
            raise ValueError('independent_events must be a nonnegative integer')
        agreement = (1.0 if sign_agreement is None else
                     _unit_interval(sign_agreement, 'sign_agreement'))
        entries = [self.get(item_id, anchor_model) for item_id in set(item_ids)]
        rates = [0.5 if entry is None else
                 (0.0 if entry.retired else _win_rate(entry)) for entry in entries]
        empirical = sum(rates) / len(rates) if rates else 0.5
        support = min(independent_events / 3.0, 1.0)
        score = (0.6 * base_score + 0.4 * empirical) * agreement
        score *= 0.5 + 0.5 * support
        score = round(min(score, 0.69 if independent_events < 3 else 1.0), 4)
        level = 'high' if score >= 0.75 else ('medium' if score >= 0.4 else 'low')
        return dict(level=level, score=score, basis=(
            f'Base score {base_score:.4f}; {independent_events} independent events; '
            f'empirical smoothed win rate {empirical:.4f} across {len(rates)} items; '
            f'sign agreement {agreement:.4f}.'))

    def save_json(self, path):
        Path(path).write_text(json.dumps(
            [asdict(entry) for entry in self._entries.values()],
            indent=2, allow_nan=False) + '\n', encoding='utf-8')

    @classmethod
    def load_json(cls, path):
        ledger = cls()
        for record in json.loads(Path(path).read_text(encoding='utf-8')):
            entry = QualityEntry(**record)
            ledger._entries[(entry.item_id, entry.anchor_model)] = entry
        return ledger

    def summary(self):
        entries = list(self._entries.values())
        retired = sum(entry.retired for entry in entries)
        return dict(active_items=len(entries) - retired, retired_items=retired,
                    average_win_rate=(sum(map(_win_rate, entries)) / len(entries)
                                      if entries else 0.5))
