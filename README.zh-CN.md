<div align="center">
  <img src="assets/castmind-hero.svg" width="760" alt="CastMind 项目插图" />
  <h1>星思 CastMind-M1</h1>
  <p><strong>情境认知驱动的时序预测基础模型</strong></p>
  <p>
    <a href="https://castmind.github.io/castmind/">项目主页</a> ·
    <a href="https://huggingface.co/ustc-zyt/CastMind-M1">Hugging Face</a> ·
    <a href="harness/README.zh-CN.md">Harness 使用说明</a>
  </p>
  <p><a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a></p>
</div>

---

星思（CastMind-M1）由中国科学技术大学认知智能全国重点实验室研发，面向复杂动态系统的时序预测。模型综合历史观测、外部情境与领域知识，支持结合现实条件变化进行预测。

## 模型概览

<p align="center">
  <img src="assets/castmind-m1-concept.jpg" width="900" alt="星思 CastMind-M1 概念示意图，展示历史模式、多源情境、推理与预测之间的关系" />
</p>

CastMind-M1 将时间序列与可能影响未来变化的情境信息结合起来，主要包含以下能力：

- **时序理解**，表示历史观测及其时间结构。
- **情境认知**，利用天气、时间安排、事件和领域知识等相关信息。
- **关联推理与未来预测**，把情境证据与可能的未来变化联系起来。

下图概括了模型的信息处理流程。

<p align="center">
  <img src="assets/castmind-m1-architecture.png" width="900" alt="CastMind-M1 模型架构图，展示多源输入经过时序理解、情境认知和关联推理后形成预测" />
</p>

## 仓库内容

本仓库同时承载 **CastMind 项目主页** 与 **CastMind 推理 Harness**。

| 路径 | 内容 |
| --- | --- |
| [`index.html`](index.html) | 项目主页入口 |
| [`assets/`](assets/) | 主页与项目配图 |
| [`harness/`](harness/README.zh-CN.md) | Python 推理编排源码和接入说明 |

模型单独发布在 [Hugging Face](https://huggingface.co/ustc-zyt/CastMind-M1)。

## 推理 Harness

Harness 将预测任务和初始预测与情境证据、模型服务端点连接起来。它会校验任务、协调有边界的工具交互、检查候选预测修改，并返回带有来源记录的选定预测。

模型服务端点以及可选的预测或情境服务由接入应用提供。环境要求、接入方式和接口示例请参阅 [Harness 使用说明](harness/README.zh-CN.md)。

## 相关链接

- [CastMind 项目主页](https://castmind.github.io/castmind/)
- [星思 CastMind-M1 · Hugging Face](https://huggingface.co/ustc-zyt/CastMind-M1)
- [CastMind-M1 推理 Harness](harness/README.zh-CN.md)
- [English README](README.md)
