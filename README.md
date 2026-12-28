<div align="center">
  <img src="assets/castmind-hero.svg" width="760" alt="CastMind project illustration" />
  <h1>CastMind-M1 · Xingsi</h1>
  <p><strong>A context-aware foundation model for time-series forecasting</strong></p>
  <p>
    <a href="https://castmind.github.io/castmind/">Project Website</a> ·
    <a href="https://huggingface.co/ustc-zyt/CastMind-M1">Hugging Face</a> ·
    <a href="harness/README.md">Harness Guide</a>
  </p>
  <p><a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a></p>
</div>

---

CastMind-M1 (星思, *Xingsi*) is a context-aware time-series forecasting model developed by the Cognitive Intelligence National Key Laboratory at the University of Science and Technology of China (USTC). It brings together historical observations, external context, and domain knowledge to support forecasts in changing real-world systems.

## Model at a glance

<p align="center">
  <img src="assets/castmind-m1-concept.jpg" width="900" alt="CastMind-M1 concept illustration showing historical patterns, contextual information, reasoning, and forecasts" />
</p>

CastMind-M1 is designed to connect a time series with the circumstances that can shape its future. Its forecasting process combines:

- **Time-series understanding** to represent historical observations and their temporal structure.
- **Context awareness** to incorporate relevant signals such as weather, schedules, events, and domain knowledge.
- **Reasoning and forecasting** to relate contextual evidence to possible future changes.

The diagram below summarizes the model's information flow.

<p align="center">
  <img src="assets/castmind-m1-architecture.png" width="900" alt="CastMind-M1 architecture from multi-source inputs through time-series understanding, context awareness, reasoning, and forecasting" />
</p>

## Repository

This repository brings together the **CastMind project website** and the **CastMind inference harness**.

| Path | Description |
| --- | --- |
| [`index.html`](index.html) | Project website entry point |
| [`assets/`](assets/) | Website and project illustrations |
| [`harness/`](harness/README.md) | Python inference orchestration source and integration guide |

The model is hosted separately on [Hugging Face](https://huggingface.co/ustc-zyt/CastMind-M1).

## Inference harness

The harness connects a forecasting task and an initial forecast with contextual evidence and a model-serving endpoint. It validates tasks, coordinates bounded tool interactions, checks candidate forecast revisions, and returns a selected forecast with its provenance.

The host application supplies the model endpoint and any optional prediction or context services. See the [Harness guide](harness/README.md) for requirements, integration details, and a runnable interface example.

## Links

- [CastMind project website](https://castmind.github.io/castmind/)
- [CastMind-M1 on Hugging Face](https://huggingface.co/ustc-zyt/CastMind-M1)
- [CastMind-M1 inference harness](harness/README.md)
- [简体中文 README](README.zh-CN.md)
