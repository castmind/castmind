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

## Evaluation results

<p align="center">
  <img src="assets/castmind-m1-size-performance.png" width="100%" alt="All-sample MAE versus model parameter count for CastMind-M1 and selected deep learning, reasoning, and agentic baselines. CastMind-M1, based on Qwen3.5-4B with SFT and RL, has an MAE of 0.8456." />
</p>

In this all-sample comparison, CastMind-M1 (Qwen3.5-4B, SFT + RL) has the lowest MAE (**0.8456**), with Cast-R1 next at **0.8661**. The difference is about **2.4%**, a modest margin that makes this an encouraging result rather than a broad claim about every forecasting setting. The cases below show how the model performs on individual tasks.

## Energy and power cases

### Electricity demand under different dispatch conditions

<p align="center">
  <img src="assets/release-load-context.png" width="100%" alt="Electricity demand forecasts under different dispatch conditions, illustrating how context changes the predicted load profile." />
</p>

The forecast changes with the dispatch context, showing how operating conditions can shape the expected electricity demand profile.

### Solar power forecasting

<p align="center">
  <img src="assets/release-solar-forecast.png" width="100%" alt="Solar power forecasting case comparing CastMind-M1 and Chronos-2 predictions with observed generation." />
</p>

This example compares CastMind-M1 and Chronos-2 with observed solar generation over the forecast horizon.

## Use the inference harness

The [Python harness](harness/castmind/) runs the forecasting workflow and returns the selected values and the sequence of edits that produced them.

1. **Connect the model.** Serve the [CastMind-M1 weights](https://huggingface.co/ustc-zyt/CastMind-M1) and connect your endpoint through the `chat_fn` callback in the [integration example](harness/README.md#inference-integration).
2. **Define the task.** Provide the time axis, past observations, and available context. Pass in your own initial forecast and quantiles, or use a local Chronos-3 Base checkpoint.
3. **Read the result.** Use `forecast_values` for the final forecast, `c0_values` for the original, and `operations_chain` to inspect the edits.

[Python 3.11+](harness/README.md#requirements) · [Selection rules](harness/README.md#candidate-selection) · [Site source](index.html)
