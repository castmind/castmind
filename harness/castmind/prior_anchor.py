"""Deployment-configured, offline canonical forecast anchor."""
import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import NormalDist, pstdev

from castmind.task_schema import normalize_task, project_for_prior
from castmind.history_tools import observed_history
from castmind.schema_codec import IDENT, canonical, digest, finite, loads, require

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
QUANTILE_KEYS = ('q10', 'q25', 'q50', 'q75', 'q90')


@dataclass(frozen=True)
class AnchorConfig:
    anchor_model: str = 'chronos3_base'
    repo_id: str | None = None
    quantiles: tuple = QUANTILES
    cache_path: str | None = None

    def __post_init__(self):
        require(tuple(self.quantiles) == QUANTILES, 'anchor_requires_five_canonical_quantiles')
        object.__setattr__(self, 'quantiles', tuple(self.quantiles))
        require(isinstance(self.anchor_model, str) and len(self.anchor_model) <= 64
                and IDENT.fullmatch(self.anchor_model), 'invalid_anchor_name')
        if self.repo_id is None:
            checkpoints = {'chronos2': 'amazon/chronos-2',
                           'chronos3_small': 'amazon/chronos-3-small',
                           'chronos3_base': 'amazon/chronos-3-base',
                           'chronos3_large': 'amazon/chronos-3-large'}
            object.__setattr__(self, 'repo_id', checkpoints.get(self.anchor_model))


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
    """Run a local Chronos checkpoint or a supplied forecasting function."""

    def __init__(self, anchor_config=None, predictor_fn=None, *, description=''):
        self._config = copy.deepcopy(anchor_config or AnchorConfig())
        self._predictor_fn = predictor_fn
        require(isinstance(description, str) and len(description) <= 320, 'invalid_forecaster_description')
        self.description = description
        self._pipeline = None

    @property
    def config(self):
        return self._config

    def _coverage(self, task, declared=None):
        ids = set(range(len(task['contexts'])))
        if declared is not None:
            require(isinstance(declared, dict), 'invalid_context_coverage')
        if declared and (declared.get('ingested_ids') or declared.get('unmodeled_ids')):
            ingested = declared.get('ingested_ids', [])
            require(isinstance(ingested, list) and all(type(i) is int and i in ids for i in ingested)
                    and len(set(ingested)) == len(ingested), 'invalid_ingested_ids')
            remaining = ids.difference(ingested)
            if 'unmodeled_ids' in declared:
                other = declared['unmodeled_ids']
                require(isinstance(other, list) and all(type(i) is int for i in other)
                        and len(other) == len(remaining) and set(other) == remaining, 'invalid_unmodeled_ids')
        elif self._predictor_fn is None:
            ingested = project_for_prior(task)['ingested_ids']
        else:
            ingested = []
        return dict(ingested_ids=ingested,
                    unmodeled_ids=[i for i in range(len(task.get('contexts', []))) if i not in ingested])

    def _cache_key(self, task):
        return digest(dict(cache_schema='castmind.anchor',
                           projected=project_for_prior(task),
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

    def _chronos(self, task):
        import numpy as np
        import torch
        if self._pipeline is None:
            if self.config.anchor_model == 'chronos2':
                from chronos import Chronos2Pipeline as Pipeline
            else:
                from chronos import Chronos3Pipeline as Pipeline
            self._pipeline = Pipeline.from_pretrained(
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
        return {key: [v + NormalDist().inv_cdf(q) * scale * (i + 1) ** .5
                      for i, v in enumerate(values)]
                for key, q in zip(QUANTILE_KEYS, QUANTILES, strict=True)}

    def run(self, task):
        task = normalize_task(task)
        use_cache = self._predictor_fn is None and bool(self.config.cache_path)
        key = self._cache_key(task) if use_cache else None
        cached = self._cached(key) if use_cache else None
        horizon = len(task['axis']['forecast'])
        if cached is not None:
            raw = copy.deepcopy(cached)
        elif self._predictor_fn is not None:
            raw = self._predictor_fn(copy.deepcopy(task), self.config)
        elif self.config.anchor_model in ('chronos2', 'chronos3_small', 'chronos3_base', 'chronos3_large'):
            raw = self._chronos(task)
        else:
            raise ValueError("Supply predictor_fn for this anchor.")
        if isinstance(raw, AnchorResult):
            raw = asdict(raw)
        elif isinstance(raw, (list, tuple)):
            raw = dict(values=list(raw))
        require(isinstance(raw, dict), 'invalid_anchor_prediction')
        coverage = self._coverage(task, raw.get('context_coverage'))
        values = validate_forecast(raw['values'], horizon)
        quantiles = raw.get('quantiles')
        synthetic = quantiles is None
        quantiles = validate_quantiles(self._synthetic_quantiles(task, values) if synthetic else quantiles, horizon)
        require(values == quantiles['q50'], 'anchor_values_must_equal_q50')
        provenance = copy.deepcopy(raw.get('provenance', {}))
        synthetic = synthetic or bool(provenance.get('synthetic_quantiles'))
        provenance.update(anchor_model=self.config.anchor_model, synthetic_quantiles=synthetic,
                          cache_hit=cached is not None)
        result = AnchorResult(values, quantiles, coverage, provenance, self.config.anchor_model)
        if cached is None and use_cache:
            path = Path(self.config.cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as stream:
                stream.write(canonical(dict(key=key, result=asdict(result))) + '\n')
        return result
