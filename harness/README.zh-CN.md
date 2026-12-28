# CastMind Harness

[English](README.md) | [简体中文](README.zh-CN.md)

CastMind Harness 是星思（CastMind-M1）的推理编排层。它将时序预测任务、初始预测、情境证据和模型服务端点连接到有边界的工具调用流程中。

[项目主页](https://castmind.github.io/castmind/) · [Hugging Face 模型页](https://huggingface.co/ustc-zyt/CastMind-M1) · [GitHub 仓库](https://github.com/castmind/castmind)

## 项目概览

Harness 负责校验任务、获取初始预测及其不确定性分位数、向模型提供任务相关证据和工具，并管理候选预测的修订。候选修订经过验证后才可被选中。最终结果包含选定的预测及其来源信息。

模型服务端点，以及外部预测、情境、知识或经验服务由接入 Harness 的应用提供。模型权重和训练数据单独托管。

## 主要组件

| 组件 | 职责 |
| --- | --- |
| `castmind.task_schema` | 规范化时序预测任务，并校验时间轴、历史序列、预测目标和情境记录。 |
| `castmind.workflow` | 协调模型交互、工具调用、候选状态和最终预测选择。 |
| `castmind.prior_anchor` | 接收外部提供的预测，或运行本地可用的受支持初始预测模型。 |
| `castmind.workbench` | 管理候选预测、支持的修改操作及其来源链。 |
| `castmind.tools` | 提供受限的历史与情境读取、分析、预测模拟、验证和选择功能。 |
| `castmind.qwen` | 适配 Qwen3.5 提示词及原生工具调用响应。 |
| `castmind.si` | 提供可选的经验检索和物理约束支持。 |

## 环境要求

需要 Python 3.11 或更高版本。核心编排使用 Python 标准库。可选集成可能需要各自的服务端或模型依赖。Qwen 分词器适配器使用 `jinja2` 和 `tokenizers`。

从仓库根目录运行应用时，请将工作目录设为 `harness/`，或将 `harness/` 加入 `PYTHONPATH`，以便 Python 导入 `castmind` 包。请接入兼容 Chat Completions 格式的模型服务适配器，并按部署需要提供可选资源。

## 推理接入

`run_v7_case` 接收规范化的预测任务、聊天回调和可选 Harness 资源。回调会收到 `messages`、`tools`、`max_tokens` 和 `thinking`，并返回包含 `choices[0].message` 的响应。

下面的示例使用应用提供的初始预测。请将初始预测模型设为 `provided`，使来源标记与传入的预测值一致。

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
    # 使用 request 中的字段调用 CastMind-M1 服务端点，
    # 并返回兼容 Chat Completions 格式的响应。
    raise NotImplementedError("请接入模型服务端点")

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

默认的 `PriorAnchorRunner` 使用 Chronos-3 Base，并要求对应检查点已在本地可用。应用也可以通过 `predictor_fn` 提供其他预测器。Harness 不会下载或包含预测器权重。

## 候选预测选择

初始预测记为候选 `C0`。模型可以请求受支持的预测模拟操作，模拟结果包含操作来源链和验证结果。标记为 `FAIL` 的候选不能提交。Harness 返回选定的合格预测，不会在选择后混合预测值。

`V7HarnessConfig` 用于设置交互限制、工具配置、消息格式、思考模式和预测修改策略。`V7Resources` 用于提供初始预测器及可选集成资源。
