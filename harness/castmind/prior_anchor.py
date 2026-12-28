"""Deployment-configured, offline canonical forecast anchor."""
import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import NormalDist, pstdev

from castmind.task_schema import normalize_task, project_for_prior
from castmind.history_tools import observed_history
from castmind.schema_codec import canonical, digest, finite, loads, require

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
QUANTILE_KEYS = ('q10', 'q25', 'q50', 'q75', 'q90')


@dataclass(frozen=True)
class AnchorConfig:
    anchor_model: str = 'chronos3_base'
    repo_id: str = 'amazon/chronos-3-base'
    quantiles: tuple = QUANTILES
    cache_path: str | None = None

    def __post_init__(self):
        require(tuple(self.quantiles) == QUANTILES, 'anchor_requires_five_canonical_quantiles')
        object.__setattr__(self, 'quantiles', tuple(self.quantiles))
        require(self.anchor_model in ('chronos3_small', 'chronos3_base', 'chronos3_large',
                                      'chronos2', 't0', 'granite', 'timestral', 'provided'), 'unknown_anchor_model')


@dataclass
class AnchorResult:
    values: list
    quantiles: dict
    context_coverage: dict = field(default_factory=lambda: dict(ingested_ids=[], unmodeled_ids=[]))
    provenance: dict = field(default_factory=dict)
    anchor_model: str = 'chronos3_base'


def validate_forecast(values, horizon):
    require(isinstance(values, (list, tuple)) and len(values) == horizon
            and all(finite(v) for v in values), 'forecast_requires_finite_exact_horizon')
    return [float(v) for v in values]


def validate_quantiles(quantiles, horizon):
    require(isinstance(quantiles, dict) and set(quantiles) == set(QUANTILE_KEYS), 'five_quantiles_required')
    result = {key: validate_forecast(quantiles[key], horizon) for key in QUANTILE_KEYS}
    require(all(all(a <= b for a, b in zip(row, row[1:]))
                for row in zip(*(result[key] for key in QUANTILE_KEYS))), 'crossed_quantiles')
    return result


class PriorAnchorRunner:
    def __init__(self, anchor_config=None, predictor_fn=None):
        self._config = copy.deepcopy(anchor_config or AnchorConfig())
        self._predictor_fn = predictor_fn
        self._pipeline = None

    @property
    def config(self):
        return self._config

    def _coverage(self, task):
        ingested = project_for_prior(
            task, include_covariates=self.config.anchor_model != 'granite')['ingested_ids']
        return dict(ingested_ids=ingested,
                    unmodeled_ids=[i for i in range(len(task.get('contexts', []))) if i not in ingested])

    def _cache_key(self, task):
        return digest(dict(cache_schema='v2_content',
                           projected=project_for_prior(task, include_covariates=self.config.anchor_model != 'granite'),
                           anchor_model=self.config.anchor_model, repo_id=self.config.repo_id,
                           quantiles=self.config.quantiles))

    def legacy_cache_key(self, task):
        return digest(dict(sample=task.get('sample_id') if task.get('sample_id') is not None else digest(task),
                           anchor_model=self.config.anchor_model, repo_id=self.config.repo_id,
                           quantiles=self.config.quantiles))

    def _cached(self, key):
        if not self.config.cache_path or not Path(self.config.cache_path).exists():
            return None
        result = None
        with Path(self.config.cache_path).open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    row = loads(line)
                    if row['key'] == key:
                        result = row['result']
        return result

    def _chronos3(self, task):
        import numpy as np
        import torch
        if self._pipeline is None:
            from chronos import Chronos3Pipeline
            self._pipeline = Chronos3Pipeline.from_pretrained(
                self.config.repo_id, device_map='cpu', dtype=torch.float32, local_files_only=True)
        row = project_for_prior(task)
        def numeric_array(values):
            return np.asarray([float('nan') if v is None else v for v in values], dtype=np.float32)
        inputs = dict(target=numeric_array(row['history']),
                      past_covariates={k: numeric_array(v) for k, v in row['past'].items()},
                      future_covariates={k: numeric_array(v) for k, v in row['future'].items()})
        with torch.inference_mode():
            predictions = self._pipeline.predict(
                [inputs], prediction_length=row['horizon'], context_length=len(row['history']),
                batch_size=1 + len(row['past']), cross_learning=False,
                limit_prediction_length=True)[0][0]
        levels = list(self._pipeline.quantiles)
        quantiles = {}
        for key, q in zip(QUANTILE_KEYS, self.config.quantiles, strict=True):
            matches = [i for i, level in enumerate(levels) if abs(float(level) - q) < 1e-7]
            require(len(matches) == 1, f'checkpoint_missing_exact_quantile:{q}')
            vals = predictions[matches[0]].detach().cpu().tolist()
            quantiles[key] = [vals[i] for i in row['indices']]
        return dict(values=quantiles['q50'], quantiles=quantiles,
                    provenance=dict(repo_id=self.config.repo_id, device='cpu', synthetic_quantiles=False))

    def _synthetic_quantiles(self, task, values):
        history = observed_history(task)
        changes = [b - a for a, b in zip(history, history[1:]) if a is not None and b is not None]
        scale = pstdev(changes) if len(changes) > 1 else 0.0
        # shortcut: constant history yields a zero-width synthetic band; use native quantiles for calibrated uncertainty.
        return {key: [v + NormalDist().inv_cdf(q) * scale * (i + 1) ** .5
                      for i, v in enumerate(values)]
                for key, q in zip(QUANTILE_KEYS, QUANTILES, strict=True)}

    def run(self, task):
        task = normalize_task(task)
        key = self._cache_key(task)
        cached = self._cached(key)
        horizon = len(task['axis']['forecast'])
        coverage = self._coverage(task)
        if cached is not None:
            raw = copy.deepcopy(cached)
        elif self._predictor_fn is not None:
            raw = self._predictor_fn(copy.deepcopy(task), self.config)
        elif self.config.anchor_model.startswith('chronos3_'):
            raw = self._chronos3(task)
        else:
            raise ValueError("Supply predictor_fn for non-Chronos-3 anchors.")
        if isinstance(raw, AnchorResult):
            raw = asdict(raw)
        elif isinstance(raw, (list, tuple)):
            raw = dict(values=list(raw))
        require(isinstance(raw, dict), 'invalid_anchor_prediction')
        values = validate_forecast(raw['values'], horizon)
        quantiles = raw.get('quantiles')
        synthetic = quantiles is None
        quantiles = validate_quantiles(self._synthetic_quantiles(task, values) if synthetic else quantiles, horizon)
        require(values == quantiles['q50'], 'anchor_values_must_equal_q50')
        provenance = copy.deepcopy(raw.get('provenance', {}))
        provenance.update(anchor_model=self.config.anchor_model, synthetic_quantiles=synthetic,
                          cache_hit=cached is not None)
        result = AnchorResult(values, quantiles, coverage, provenance, self.config.anchor_model)
        if cached is None and self.config.cache_path:
            path = Path(self.config.cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as stream:
                stream.write(canonical(dict(key=key, result=asdict(result))) + '\n')
        return result
