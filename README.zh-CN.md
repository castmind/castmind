# 星思 CastMind-M1

[English](README.md) | [简体中文](README.zh-CN.md)

星思（CastMind-M1）是中国科学技术大学认知智能全国重点实验室研发的情境认知时序预测模型。模型结合历史观测与情境信息，用于复杂动态系统的时序预测。

[项目主页](https://castmind.github.io/castmind/) · [Hugging Face 模型页](https://huggingface.co/ustc-zyt/CastMind-M1)

## 仓库内容

本仓库同时包含 CastMind 项目主页和用于星思时序预测的推理编排 Harness。

- [`harness/`](harness/README.zh-CN.md) 提供 Python 推理编排源码和使用说明。
- 仓库根目录包含主页源码与配套资源。
- 模型权重和训练数据单独托管于 [Hugging Face](https://huggingface.co/ustc-zyt/CastMind-M1)。

## Harness

Harness 负责校验预测任务、向模型提供初始预测和相关情境、管理有边界的工具调用，并在选定前验证候选预测修改。应用需要接入模型服务端点，并按需提供预测或情境服务。

接入接口和示例请参阅 [Harness 使用说明](harness/README.zh-CN.md)。

## 相关链接

- [项目主页](https://castmind.github.io/castmind/)
- [星思 CastMind-M1 模型](https://huggingface.co/ustc-zyt/CastMind-M1)
- [Harness 使用说明](harness/README.zh-CN.md)
