<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/castmind-hero-dark.png" />
    <img src="assets/castmind-hero.svg" width="380" alt="星思 CastMind" />
  </picture>
  <h1>CastMind-M1</h1>
  <p><strong>A context-aware foundation model for time‑series reasoning</strong></p>
  <p>
    <a href="https://castmind.github.io/?lang=en">Website</a> ·
    <a href="https://huggingface.co/USTC-AGI/CastMind-M1">Hugging Face</a> ·
    <a href="https://modelscope.cn/models/USTC-AGI/CastMind-M1/files">ModelScope</a> ·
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

## Evaluation results

<p align="center">
  <img src="assets/castmind-m1-size-performance.png" width="100%" alt="All-sample MAE versus model parameter count for CastMind-M1 and selected deep learning, reasoning, and agentic baselines. CastMind-M1, based on Qwen3.5-4B with SFT and RL, has an MAE of 0.8456." />
</p>

Across all samples, CastMind-M1 achieves the lowest MAE among the models shown (**0.8456**), a **2.4%** reduction compared with Cast-R1 (0.8661).

## ⚡ Energy and Power Applications

### Electricity Demand Forecasting under Dynamic Dispatch Conditions

<p align="center">
  <img src="assets/release-load-context.png" width="100%" alt="Demand forecasts with and without the scheduled load reduction differ only from 13:00 to 17:00. At 15:00, the forecast rises from 20,798 MW to 22,173 MW after cancellation." />
</p>

CastMind-M1 accurately interprets changes in dispatch instructions and translates them into precise demand adjustments. When a scheduled load reduction is canceled, it predicts a **1,375 MW increase** in electricity demand at 15:00, while precisely restricting adjustments to the affected **4 hours out of a 168-hour forecast horizon**, demonstrating fine-grained contextual understanding and temporal reasoning.

### Weather-Aware Solar Power Forecasting

<p align="center">
  <img src="assets/release-solar-forecast.png" width="100%" alt="Observed solar output and forecasts from CastMind-M1 and Chronos-2, with rainfall periods shaded. Output peaks at 11:00 and drops sharply by 13:00." />
</p>

By incorporating rainfall information, CastMind-M1 accurately captures both the solar generation peak and the subsequent sharp decline. At 11:00, it predicts a peak output of **13.464 kW**, closely matching the observed **13.334 kW** with a relative error of only **0.97%**.

## Use the inference harness

The [Python harness](harness/castmind/) runs the forecasting workflow and returns the selected values and the sequence of edits that produced them.

1. **Connect the model.** Download the CastMind-M1 weights from [Hugging Face](https://huggingface.co/USTC-AGI/CastMind-M1) or [ModelScope](https://modelscope.cn/models/USTC-AGI/CastMind-M1/files). Serve the model and connect your endpoint through the `chat_fn` callback in the [integration example](harness/README.md#fixed-prior).
2. **Define the task.** Provide the time axis, past observations, and available context. Pass in your own initial forecast and quantiles, or use a local Chronos-3 Base checkpoint.
3. **Read the result.** Use `forecast_values` for the final forecast, `c0_values` for the original, and `operations_chain` to inspect the edits.

[Python 3.11+](harness/README.md#requirements) · [Selection rules](harness/README.md#candidate-selection) · [Site source](https://github.com/castmind/castmind.github.io)
