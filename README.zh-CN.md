<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/castmind-hero-dark.png" />
    <img src="assets/castmind-hero.svg" width="380" alt="星思 CastMind" />
  </picture>
  <h1>星思 CastMind-M1</h1>
  <p><strong>情境认知驱动的时序推演基础模型</strong></p>
  <p>
    <a href="https://castmind.github.io/">项目主页</a> ·
    <a href="https://huggingface.co/USTC-AGI/CastMind-M1">Hugging Face</a> ·
    <a href="https://modelscope.cn/models/USTC-AGI/CastMind-M1/files">魔搭社区</a> ·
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

## 实验结果

<p align="center">
  <img src="assets/castmind-m1-size-performance.png" width="100%" alt="星思与部分深度学习、推理和智能体基线的全部样本 MAE 及模型参数量对比。基于 Qwen3.5-4B 并经过 SFT 和 RL 的 CastMind-M1，MAE 为 0.8456。" />
</p>

CastMind-M1 的全样本 MAE 为 **0.8456**，是图中最低值，较 Cast-R1（0.8661）降低 **2.4%**。

## ⚡ 能源与电力应用

### 动态调度下的电力负荷预测

<p align="center">
  <img src="assets/release-load-context.png" width="100%" alt="按计划削减负荷与取消计划两种情境下的预测曲线仅在 13:00 至 17:00 之间出现差异。取消计划后，15:00 的预测负荷从 2,079.8 万千瓦升至 2,217.3 万千瓦。" />
</p>

原定于 13:00 至 17:00 的负荷削减计划取消后，CastMind-M1 将 15:00 的预测负荷上调了 **137.5 万千瓦（1,375 MW）**。在 168 小时的预测期内，模型仅调整了调度通知涉及的 **4 小时**，其余 164 小时的预测保持不变。

### 融合气象信息的光伏功率预测

<p align="center">
  <img src="assets/release-solar-forecast.png" width="100%" alt="光伏实测功率与 CastMind-M1、Chronos-2 的预测曲线对比，浅蓝色标出降雨时段。光伏功率在 11:00 达峰，随后快速回落至 13:00 的低点。" />
</p>

结合降雨信息，CastMind-M1 准确预测了光伏出力的峰值及随后快速回落的走势。11:00 的预测峰值为 **13.464 千瓦**，实测为 **13.334 千瓦**，相对误差仅为 **0.97%**。

## 接入推理 Harness

[Python 版 Harness](harness/castmind/) 负责校验任务、调用工具并返回选定的预测值及其修改记录。

1. **连接模型服务。** 从 [Hugging Face](https://huggingface.co/USTC-AGI/CastMind-M1) 或[魔搭社区](https://modelscope.cn/models/USTC-AGI/CastMind-M1/files) 下载 CastMind-M1 权重并部署模型，在[接入示例](harness/README.zh-CN.md#固定先验)的 `chat_fn` 回调中调用模型服务。
2. **提供预测任务。** 传入时间轴、历史观测和可用的情境信息。可以自行提供初始预测和分位数，也可以使用本地的 Chronos-3 Base 模型生成。
3. **查看预测结果。** `forecast_values` 是最终预测，`c0_values` 是初始预测，`operations_chain` 记录了从初始预测到最终预测的各步修改。

[Python 3.11+](harness/README.zh-CN.md#环境要求) · [选择规则](harness/README.zh-CN.md#候选预测选择) · [主页源码](https://github.com/castmind/castmind.github.io)
