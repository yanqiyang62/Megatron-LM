# Megatron-LM 项目体检：数据源与图表口径

## 快照边界

- 本地仓库：`main@48a887fecd01674346f724dcf44f417f455989f0`，最近提交日期为 2026-07-10。
- 活跃度本期：2025-07-01 至 2026-06-30；对比期：2024-07-01 至 2025-06-30。两个窗口都是完整的 12 个月。
- 月度趋势：2023-01-01 至 2026-07-14；2026-07 明确标为部分月。
- GitHub 动态指标与路线图：2026-07-14 人工复核的公开页面快照。

## 权威数据源

1. 本地完整 Git 历史、HEAD 追踪文件和 Core tags，由 `generate_analysis.py` 读取。
2. [NVIDIA/Megatron-LM 仓库](https://github.com/NVIDIA/Megatron-LM)：Stars、Forks、开放 Issue/PR 约数。
3. [GitHub Releases](https://github.com/NVIDIA/Megatron-LM/releases)：最新正式版本和发布日期。
4. [总体路线图 #4003](https://github.com/NVIDIA/Megatron-LM/issues/4003)：FSDP、配置统一、减少全局变量、训练循环模块化等方向。
5. [DeepSeek-V4 tracker #4468](https://github.com/NVIDIA/Megatron-LM/issues/4468)：架构、长上下文、Muon、FP4/FP8、融合与 Bridge 示例状态。
6. [2026 Q2 MoE 路线图 #4815](https://github.com/NVIDIA/Megatron-LM/issues/4815)：MoE、新架构、并行通信和 Blackwell 优化。

## 图表映射

| 图表 | 数据集 | 目的 | 重要限制 |
| --- | --- | --- | --- |
| 每月提交数 | `monthly_commits` | 观察长期活动趋势和波动 | 2026-07 只有 14 天 |
| 区域触达比较 | `area_comparison` | 比较两个完整窗口的工程重心 | 区域是多标签，不能相加为总提交数 |
| Core 模块规模 | `core_modules` | 理解 Core 的维护表面积 | 文件数不代表复杂度或价值 |
| 测试资产清单 | `test_assets` | 展示测试矩阵的工程体量 | 各类定义不同且可能重叠 |
| minor 版本间隔 | `release_intervals` | 观察发布节奏 | 使用本地 tag `creatordate`，不是所有 GitHub release 事件 |

作者身份集中度保留在正文 inspect 与 `contributors` 数据集中，没有单独绘图：可移植阅读器在长报告中同时渲染该 leaderboard 时会产生 8px 横向溢出；报告优先保证桌面和移动端验收通过。

## 计算定义

- “区域触达提交数”：一个提交在每个区域最多计一次，但可同时属于多个区域。
- “非 bot 作者身份”：按 author email 去重，排除名称或邮箱中明显的 bot 标记；不尝试把不同邮箱合并成同一个自然人。时间窗口仍按 committer date 切分，以便与 `git log --since/--until` 的活动窗口一致。
- “代码物理行”：对追踪文件中 `.py/.cu/.cuh/.cpp/.h` 等代码扩展名逐行计数。它不是逻辑代码行、复杂度或质量指标。
- “测试资产”：按稳定路径和文件名模式计数；数量用于描述规模，不能直接推出覆盖率、flake 率或缺陷逃逸率。
- “minor 版本间隔”：0.13.0–0.18.0 非 RC tag 的 `creatordate` 之差；0.13.0 只作为基线，不在图中显示空间隔。

## 复现

从仓库根目录执行：

```bash
python3 docs/project-analysis/generate_analysis.py
```

输出：

- `analysis_data.json`：审阅后的计算结果和图表数据集。
- `artifact.json`：可移植报告的 canonical manifest、snapshot 与 sources。
- `megatron_lm_analysis.ipynb`：无需第三方包的交互检查附录；权威计算仍在生成脚本中。

## 解释边界

本分析适合回答“项目在做什么、活动重心如何变化、平台化边界在哪里、下一步治理重点是什么”。它不能单独回答性能回归、用户采用率、CI GPU 成本、PR lead time、测试覆盖率或生产缺陷率；这些问题需要额外的 CI、Issue/PR 事件和使用遥测数据。
