# CastMind Harness

[English](README.md) | [简体中文](README.zh-CN.md)

CastMind Harness is the inference orchestration layer for CastMind-M1 (星思), a context-aware time-series forecasting model. It connects a forecasting task, an initial forecast, contextual evidence, and a model-serving endpoint in a bounded tool-use workflow.

[Project homepage](https://castmind.github.io/castmind/) · [CastMind-M1 on Hugging Face](https://huggingface.co/USTC-AGI/CastMind-M1) · [GitHub repository](https://github.com/castmind/castmind)

## Overview

The harness validates the task, obtains an initial forecast and uncertainty quantiles, presents the model with task-relevant evidence and tools, and manages candidate forecast revisions. Candidate revisions pass through verification before they can be selected. The result includes the selected forecast and its provenance.

The model-serving endpoint and external prediction, context, knowledge, or experience services are supplied by the application using the harness. Model weights and training data are hosted separately.

## Main components

| Component | Role |
| --- | --- |
| `castmind.task_schema` | Normalize forecasting tasks and validate their time axes, histories, targets, and context records. |
| `castmind.workflow` | Coordinate model interaction, tool calls, candidate state, and final forecast selection. |
| `castmind.prior_anchor` | Accept an injected forecast or run a locally available supported anchor model. |
| `castmind.workbench` | Track forecast candidates, supported edits, and their lineage. |
| `castmind.tools` | Provide bounded history and context access, analysis, forecast simulation, verification, and selection. |
| `castmind.qwen` | Adapt Qwen3.5 prompts and native tool-call responses for inference. |
| `castmind.si` | Provide optional experience retrieval and physical-constraint support. |

## Requirements

Python 3.11 or newer is required. Core orchestration uses the Python standard library. Optional integrations may require their serving or model-specific dependencies. The Qwen tokenizer adapter uses `jinja2` and `tokenizers`.

From the repository root, run your application with `harness/` as the working directory, or add `harness/` to `PYTHONPATH`, so Python can import the `castmind` package. Connect a chat-completion-compatible serving adapter and provide any optional resources required by your deployment.

## Inference integration

`run_v7_case` accepts a normalized forecasting task, a chat callback, and optional harness resources. The callback receives `messages`, `tools`, `max_tokens`, and `thinking`, and returns a response with `choices[0].message`.

The example below uses an application-provided anchor forecast. Set the anchor model to `provided` so its provenance matches the supplied values.

```python
import asyncio

from castmind import AnchorConfig, AnchorResult, PriorAnchorRunner
from castmind import V7HarnessConfig, V7Resources, run_v7_case

task = {
    "axis": {
        "kind": "index",
        "history": list(range(8)),
        "forecast": list(range(8, 12)),
    },
    "history": {"values": [10.0, 11.0, 10.5, 12.0, 12.5, 12.0, 13.0, 13.5]},
    "forecast": {"name": "load", "unit": "MW"},
    "contexts": [],
}

anchor = AnchorResult(
    values=[13.8, 14.0, 14.2, 14.4],
    quantiles={
        "q10": [12.0, 12.1, 12.2, 12.3],
        "q25": [12.9, 13.0, 13.1, 13.2],
        "q50": [13.8, 14.0, 14.2, 14.4],
        "q75": [14.7, 15.0, 15.3, 15.6],
        "q90": [15.6, 16.0, 16.4, 16.8],
    },
    anchor_model="provided",
)

resources = V7Resources(
    anchor_runner=PriorAnchorRunner(
        AnchorConfig(anchor_model="provided"),
        predictor_fn=lambda task, config: anchor,
    )
)

async def chat_fn(request):
    # Call the CastMind-M1 serving endpoint with request fields and return
    # its chat-completion-compatible response.
    raise NotImplementedError("Connect a model-serving endpoint")

async def main():
    result = await run_v7_case(
        task,
        chat_fn,
        config=V7HarnessConfig(tool_profile="lean", edit_style="balanced"),
        resources=resources,
    )
    print(result["forecast_values"])

asyncio.run(main())
```

The default `PriorAnchorRunner` configuration uses Chronos-3 Base and expects its checkpoint to be available locally. An application can provide a different predictor through `predictor_fn`. The harness does not fetch or include predictor weights.

## Candidate selection

The initial forecast is candidate `C0`. The model may request supported forecast simulations, which carry operation lineage and verification results. Candidates marked `FAIL` cannot be committed. The harness returns the selected eligible forecast without blending it after selection.

`V7HarnessConfig` sets interaction limits, tool profile, wire format, thinking mode, and forecast-edit policy. `V7Resources` supplies the anchor predictor and optional integrations.
