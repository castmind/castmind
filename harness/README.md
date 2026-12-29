# CastMind Harness

[English](README.md) | [简体中文](README.zh-CN.md)

CastMind Harness is the inference orchestration layer for CastMind-M1 (星思), a context-aware time-series forecasting model. It connects a forecasting task, an initial forecast, contextual evidence, and a model-serving endpoint in a bounded tool-use workflow.

[Project homepage](https://castmind.github.io/castmind/) · [CastMind-M1 on Hugging Face](https://huggingface.co/USTC-AGI/CastMind-M1) · [CastMind-M1 on ModelScope](https://modelscope.cn/models/USTC-AGI/CastMind-M1/files) · [GitHub repository](https://github.com/castmind/castmind)

## Installation

Use Python 3.11 or later. From the repository root, run `python -m pip install ./harness` or add `harness/` to `PYTHONPATH`. The orchestration layer uses the standard library. Local Chronos inference requires NumPy, PyTorch, a `chronos` installation providing the matching pipeline, and local model weights. Install the Qwen template dependencies with `python -m pip install "./harness[qwen]"`.

## Fixed prior

Chronos-3 Base produces the initial forecast C0 by default. With `enable_model_selection=False`, the model sees no alternative forecasters or selection tool. Registering extra forecasters does not add a model request.

```python
from castmind import HarnessConfig, HarnessResources, PriorAnchorRunner, run_case

resources = HarnessResources(anchor_runner=PriorAnchorRunner())

async def forecast(task, chat_fn):
    result = await run_case(
        task, chat_fn, resources=resources,
        config=HarnessConfig(enable_model_selection=False),
    )
    return result["forecast_values"]
```

Supply `axis.history`, `axis.forecast`, `history.values` and `contexts` in `task`. Include the target `name` and `unit` in `history`. The forecast axis contains timestamps only. Future covariates should be available at the forecast origin.

The synchronous or asynchronous `chat_fn(request)` callback receives `messages`, `tools`, `max_tokens` and `thinking` and returns a dictionary containing `choices[0].message`. Native tool calls are the default. Synchronous applications can use `run_case_sync`.

## Optional model selection

When enabled, a separate `select_forecaster` request precedes C0. The model receives a summary of the history, frequency, horizon, covariate counts and model descriptions. Only the selected forecaster runs. The selection request contributes to total usage and leaves the forecast turn budget intact.

The initial choices are the default prior, `seasonal_naive` and damped exponential smoothing (`ets`). The example adds a local Chronos-2 model. Reuse runner instances to retain loaded weights.

```python
from castmind import AnchorConfig

models = HarnessResources(
    anchor_runner=resources.anchor_runner,
    forecasters=(
        PriorAnchorRunner(AnchorConfig(anchor_model="chronos2")),
    ),
)

async def forecast_with_selection(task, chat_fn):
    return await run_case(
        task, chat_fn, resources=models,
        config=HarnessConfig(enable_model_selection=True),
    )
```

An invalid or truncated selection uses the default prior. Serving and checkpoint errors propagate to the caller. `result["model_selection"]` records the options, status and selected model. `selection_usage` records selection usage and `usage` includes all requests. The two selection fields are omitted when selection is off.

## Custom forecasters

Wrap a model such as TimesFM, Moirai or Sundial in a synchronous `predict(task, config)` callback. Give it a unique name and describe the patterns it supports. Return a list of values, a dictionary or an `AnchorResult` in forecast order. `castmind.task_schema.project_for_prior(task)` provides aligned history and numeric covariates.

```python
def with_forecaster(name, description, predict):
    runner = PriorAnchorRunner(
        AnchorConfig(anchor_model=name),
        predictor_fn=predict,
        description=description,
    )
    return HarnessResources(
        anchor_runner=resources.anchor_runner,
        forecasters=(runner,),
    )
```

Supply `q10`, `q25`, `q50`, `q75` and `q90` for native quantiles, with point forecasts equal to `q50`. For point forecasts alone the runner estimates intervals from historical differences and marks them in `anchor_provenance`. Declare the consumed and remaining context IDs as `ingested_ids` and `unmodeled_ids` in `context_coverage`. Custom predictors default to no consumed context and manage their own caches.

## Results

`forecast_values` contains the final series. `anchor_model` identifies the source of C0 and `selected_candidate_id` identifies the selected candidate. `commit_origin` distinguishes explicit selection (`explicit`), a verified candidate selected automatically (`fallback_verified`) and the initial forecast (`fallback_c0`). Candidates marked `FAIL` cannot be committed.
