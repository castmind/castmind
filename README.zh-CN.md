<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/castmind-hero-dark.png" />
    <img src="assets/castmind-hero.svg" width="380" alt="星思 CastMind" />
  </picture>
  <h1>星思 CastMind-M1</h1>
  <p><strong>情境认知驱动的时序推演基础模型</strong></p>
  <p>
    <a href="https://castmind.github.io/castmind/">项目主页</a> ·
    <a href="https://huggingface.co/ustc-zyt/CastMind-M1">Hugging Face</a> ·
    <a href="harness/README.zh-CN.md">Harness</a> ·
    <a href="README.md" lang="en">English</a>
  </p>
</div>

**星思（CastMind-M1）** 由中国科学技术大学认知智能全国重点实验室研发，将时序预测与大语言模型的推理能力相结合。模型根据历史观测、天气、日历、事件和领域知识，判断**是否需要调整预测、调整哪些时段、调整多大幅度**，可用于电力负荷和光伏发电功率预测。

星思面向仅凭历史观测难以解释未来变化的预测任务，综合利用**历史演化规律、当前状态和外部情境**，例如天气、日程与事件。模型分析这些信息与目标序列之间的联系，推理其可能影响，并生成可检查、可校验的预测结果。

<p align="center">
  <img src="assets/castmind-m1-concept.jpg" width="100%" alt="同一段历史负荷在不同的天气和日程安排下，可能对应不同的未来走势。星思结合多源情境与领域知识推演未来负荷。" />
</p>

## 星思如何调整预测

星思从一条初始预测曲线出发，查看历史观测，查找相关情境信息，并模拟调整特定时段后的走势。**CastMind Harness** 会逐一校验候选曲线。模型可以采用符合要求的修正方案，也可以保留初始预测。

<p align="center">
  <img src="assets/castmind-m1-architecture.png" width="832" alt="星思分别提取历史时序和情境特征，推理二者之间的联系，给出预测数值及其依据。" />
</p>

> **World2TS · 停车楼用电负荷预测**
>
> 在[项目主页的能源电力案例](https://castmind.github.io/castmind/#cases)中，停车楼连续三天的日间最低负荷都低于 6 千瓦，入夜后又回到 9 千瓦以上。预测次日负荷时，星思**只下调了 8 点至 16 点的预测**，每个整点下调 0.5 千瓦。全天 MAE 从 0.345 降至 0.175 千瓦。如果全天都下调相同幅度，MAE 反而会升至 0.350 千瓦。

## 评测结果

以下结果来自不同评测设置。除情境鲁棒性结果使用归一化 MAE 外，其余均为对应任务和比较范围内的 MAE。

| 评测设置 | 结果 | 范围 |
| --- | --- | --- |
| 通用时序预测 | **平均 MAE 降低 11.9%** | CastMind-M1 4B 在四项基准、12 个应用领域上的结果；对照发布评测图中十种方案，其中包括时序预测模型、推理模型和智能体方案 |
| 情境鲁棒性 | **归一化 MAE 降低 27.1%** | 五类情境、五轮评测的平均结果；相较 Chronos-3 Base 从 0.6217 降至 0.4535 |
| 能源与电力预测 | **MAE 降低 31.3%** | Time-MMD、CiK、FEV-Text 共 108 题；取五轮评测中综合误差最低的一轮，与 Chronos-3 Base 比较（0.5724 → 0.3932） |

在能源与电力评测中，CastMind-M1 在 CiK 上相较 Chronos-3 Base 的 MAE 降低 **67.8%**。这是 CiK 单项基准的结果，不代表发布稿所述六大基准的整体降幅。

## 能源与电力案例

[项目主页](https://castmind.github.io/castmind/#cases)展示了电力负荷和光伏发电功率预测案例。在上文的 World2TS 停车楼案例中，星思只调整特定时段，使次日 24 小时 MAE 从 0.345 千瓦降至 0.175 千瓦。光伏案例中，星思 11:00 的预测值为 13.464 千瓦，实测值为 13.334 千瓦。案例页面提供任务背景与可视化结果。

## 接入推理 Harness

[Python 版 Harness](harness/castmind/) 负责校验任务、调用工具并返回选定的预测值及其修改记录。

1. **连接模型服务。** 部署 [CastMind-M1 权重](https://huggingface.co/ustc-zyt/CastMind-M1)，在[接入示例](harness/README.zh-CN.md#推理接入)的 `chat_fn` 回调中调用模型服务。
2. **提供预测任务。** 传入时间轴、历史观测和可用的情境信息。可以自行提供初始预测和分位数，也可以使用本地的 Chronos-3 Base 模型生成。
3. **查看预测结果。** `forecast_values` 是最终预测，`c0_values` 是初始预测，`operations_chain` 记录了从初始预测到最终预测的各步修改。

[Python 3.11+](harness/README.zh-CN.md#环境要求) · [选择规则](harness/README.zh-CN.md#候选预测选择) · [主页源码](index.html)
