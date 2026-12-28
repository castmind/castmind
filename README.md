# CastMind-M1 (Xingsi)

[English](README.md) | [简体中文](README.zh-CN.md)

CastMind-M1 (星思) is a context-aware time-series forecasting model developed by the Cognitive Intelligence National Key Laboratory at the University of Science and Technology of China. It combines historical observations with contextual information to support forecasting in dynamic systems.

[Project website](https://castmind.github.io/castmind/) · [CastMind-M1 on Hugging Face](https://huggingface.co/ustc-zyt/CastMind-M1)

## Repository

This repository contains the CastMind project website and the inference harness used to orchestrate context-aware forecasting with CastMind-M1.

- [`harness/`](harness/README.md) contains the Python inference orchestration source and usage guide.
- The repository root contains the website source and assets.
- Model weights and training data are hosted separately on [Hugging Face](https://huggingface.co/ustc-zyt/CastMind-M1).

## Harness

The harness validates forecasting tasks, supplies an initial forecast and relevant context to the model, manages bounded tool calls, and verifies candidate forecast revisions before selection. Applications connect their model-serving endpoint and provide optional prediction or context services.

See the [Harness documentation](harness/README.md) for the integration interface and an example.

## Links

- [Project website](https://castmind.github.io/castmind/)
- [CastMind-M1 model](https://huggingface.co/ustc-zyt/CastMind-M1)
- [Harness guide](harness/README.md)
