# CastMind Harness

[English](README.md) | [简体中文](README.zh-CN.md)

CastMind Harness 是星思（CastMind-M1）的推理编排层。它将时序预测任务、初始预测、情境证据和模型服务端点连接到有边界的工具调用流程中。

[项目主页](https://castmind.github.io/castmind/) · [Hugging Face 模型页](https://huggingface.co/USTC-AGI/CastMind-M1) · [魔搭社区模型页](https://modelscope.cn/models/USTC-AGI/CastMind-M1/files) · [GitHub 仓库](https://github.com/castmind/castmind)

## 安装

需要 Python 3.11 或更高版本。在仓库根目录执行 `python -m pip install ./harness`，或将 `harness/` 加入 `PYTHONPATH`。编排层仅使用 Python 标准库。直接运行 Chronos 需要 NumPy、PyTorch、提供对应 Pipeline 的 `chronos` 包及本地模型权重。Qwen 模板适配器的依赖可通过 `python -m pip install "./harness[qwen]"` 安装。

## 固定先验

默认使用 Chronos-3 Base 生成初始预测 C0。`enable_model_selection` 默认为 `False`。即使应用注册了其他预测器，模型也看不到备选列表和选模工具，且不会增加选模请求。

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

`task` 包含 `axis.history`、`axis.forecast`、`history.values` 和 `contexts`。在 `history` 中提供目标的 `name` 与 `unit`。预测时间轴只包含时间戳。已知未来协变量应在预测原点可用。

`chat_fn(request)` 接收 `messages`、`tools`、`max_tokens` 和 `thinking`，返回包含 `choices[0].message` 的字典。默认采用原生工具调用，支持同步和异步回调。同步应用也可使用 `run_case_sync`。

## 可选的先验选模

打开开关后，在生成 C0 前单独请求一次 `select_forecaster`。模型根据历史摘要、频率、预测长度、协变量数量和预测器说明选定一个模型。仅运行选中的预测器，随后沿用相同的候选修正和校验流程。选模请求单独计入用量，不占用预测轮次。

内置选项为默认先验、季节性朴素预测 `seasonal_naive` 和阻尼指数平滑 `ets`。以下示例再加入本地 Chronos-2。重复使用预测器实例可以复用已加载的权重。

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

选模回复无效或被截断时使用默认先验。模型服务或权重加载错误会返回给调用方。`result["model_selection"]` 包含备选模型、选择状态和实际选择，`selection_usage` 记录这次请求的用量，`usage` 为总用量。关闭选模时不返回这两个额外字段。

## 接入其他预测器

应用可将 TimesFM、Moirai、Sundial 等本地模型或已有服务封装为 `predict(task, config)`。每个注册名称应唯一，`description` 简要描述模型适用的序列特征。预测器为同步函数，按 `axis.forecast` 的顺序返回数值列表、字典或 `AnchorResult`。可通过 `castmind.task_schema.project_for_prior(task)` 获取对齐的历史目标和数值协变量。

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

提供原生分位数时使用 `q10`、`q25`、`q50`、`q75`、`q90`，点预测需等于 `q50`。仅提供点预测时，系统根据历史差分生成近似区间，并在 `anchor_provenance` 中标记。外接预测器可通过 `context_coverage` 返回实际使用的 `ingested_ids` 和未使用的 `unmodeled_ids`，未声明时按未使用处理。自定义预测器自行管理缓存。

## 预测结果

`forecast_values` 是最终序列，`anchor_model` 是产生 C0 的模型。`selected_candidate_id` 表示最后选择的候选。`commit_origin` 区分主动提交 `explicit`、自动采用已通过校验的候选 `fallback_verified` 和保留初始预测 `fallback_c0`。标记为 `FAIL` 的候选不能提交。
