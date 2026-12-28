<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/castmind-hero-dark.png" />
    <img src="assets/castmind-hero.svg" width="380" alt="星思 CastMind" />
  </picture>
  <h1>CastMind-M1</h1>
  <p><strong>A context-aware foundation model for time‑series reasoning</strong></p>
  <p>
    <a href="https://castmind.github.io/castmind/?lang=en">Website</a> ·
    <a href="https://huggingface.co/ustc-zyt/CastMind-M1">Hugging Face</a> ·
    <a href="harness/README.md">Harness</a> ·
    <a href="README.zh-CN.md" lang="zh-CN">简体中文</a>
  </p>
</div>

**CastMind-M1** (星思, *Xingsi*) combines time-series forecasting with language model reasoning. It uses weather reports, calendars, event descriptions, and domain knowledge to decide **whether, when, and by how much** to revise a forecast. Applications include electricity demand and solar power forecasting.

The model was developed at the State Key Laboratory of Cognitive Intelligence, University of Science and Technology of China (USTC).

CastMind-M1 is designed for forecasting tasks where the observed history alone may not explain what happens next. It brings together three kinds of evidence: **historical dynamics**, **current conditions**, and **external context** such as weather, schedules, and events. The model relates these signals to the target series, reasons about their likely effect, and produces a forecast that can be inspected and checked.

<p align="center">
  <img src="assets/castmind-m1-concept.jpg" width="100%" alt="The same load history can lead to different forecasts depending on the weather, schedule, and domain knowledge." />
</p>

## How forecasts change

Given an initial forecast, CastMind can inspect past observations, look up relevant context, and simulate changes to specific time intervals. The **CastMind Harness** checks each proposed revision. The model can select an eligible revision or keep the original forecast.

<p align="center">
  <img src="assets/castmind-m1-architecture.png" width="832" alt="CastMind-M1 encodes historical patterns and context, reasons about their relationship, and produces a numerical forecast with supporting evidence." />
</p>

> **World2TS · Parking garage electricity demand**
>
> In the [Energy & Power case study](https://castmind.github.io/castmind/?lang=en#cases), demand dipped below 6 kW during the day and rose above 9 kW each evening for three consecutive days. CastMind lowered the next day’s forecast by 0.5 kW **only from 08:00 through 16:00**. That brought the 24-hour MAE down from 0.345 to 0.175 kW. Applying the same reduction all day would have raised it to 0.350 kW.

## Evaluation highlights

Results below summarize distinct evaluation settings. MAE is reported for the task and comparison named in each row; the robustness result uses normalized MAE.

| Evaluation setting | Result | Scope |
| --- | --- | --- |
| General time-series forecasting | **11.9% lower average MAE** | CastMind-M1 4B across four benchmarks and 12 application domains, compared with the ten methods shown in the release evaluation, including forecasting models and reasoning or agent systems |
| Context robustness | **27.1% lower normalized MAE** | Average across five context types and five evaluation rounds, compared with Chronos-3 Base (0.6217 → 0.4535) |
| Energy and power forecasting | **31.3% lower MAE** | Time-MMD, CiK, and FEV-Text, 108 tasks; the lowest aggregate-error round among five rounds, compared with Chronos-3 Base (0.5724 → 0.3932) |

Within the energy and power evaluation, CastMind-M1 reduced MAE by **67.8% on CiK** relative to Chronos-3 Base. This is a benchmark-specific result and should not be read as the overall reduction across all six benchmarks mentioned in the release.

## Energy and power examples

The [project website](https://castmind.github.io/castmind/?lang=en#cases) presents examples from electricity demand and solar power forecasting. In the World2TS parking-garage case above, a time-localized adjustment improved the next-day 24-hour MAE from 0.345 to 0.175 kW. For the solar example, the model's 11:00 forecast was 13.464 kW against an observed 13.334 kW. The accompanying case page provides the task context and visualization.

## Use the inference harness

The [Python harness](harness/castmind/) runs the forecasting workflow and returns the selected values and the sequence of edits that produced them.

1. **Connect the model.** Serve the [CastMind-M1 weights](https://huggingface.co/ustc-zyt/CastMind-M1) and connect your endpoint through the `chat_fn` callback in the [integration example](harness/README.md#inference-integration).
2. **Define the task.** Provide the time axis, past observations, and available context. Pass in your own initial forecast and quantiles, or use a local Chronos-3 Base checkpoint.
3. **Read the result.** Use `forecast_values` for the final forecast, `c0_values` for the original, and `operations_chain` to inspect the edits.

[Python 3.11+](harness/README.md#requirements) · [Selection rules](harness/README.md#candidate-selection) · [Site source](index.html)
