# docs 目录索引

**最后更新**：2026-09-19
**文档总数**：32 份（本目录）+ 7 份代码目录内文档

本目录是项目的**唯一文档入口**。所有研究性文档、状态追踪、参考资料均已归类于此，**项目根目录不再保留任何文档**。

图例：✅ 当前有效　📌 历史记录（结论正确，不再更新）　⚠️ 已过时（勿引用其结论）　📚 资料

---

## 目录结构

```text
docs/
├── README.md                本文件（项目文档唯一入口）
├── 01-课题定义/              做什么
├── 02-实验方案/              怎么做
├── 03-方法与实现/            算法长什么样
├── 04-实验结论/              实际跑出了什么
├── 05-方法学核查/            文献到底说了什么
├── 06-汇报材料/              说给别人听
├── 07-项目状态/              做到哪了（整体已过时，仅存档）
└── 08-参考资料/              原始资料与文献
```

**项目根目录现在只有 `code/` 与 `docs/` 两个目录**，无散落文档。

代码目录内的文档（各级 `code/*/README.md`、`code/enhance_sr_pinn_rk/loss_function.md`、`code/sr_pinn_rk/SEED_STUDY.md`）**保留原地**，与代码同目录便于查阅。完整清单见文末"相关文件"。

---

## 01-课题定义

| 文档 | 状态 | 说明 |
|---|---|---|
| `docs/01-课题定义/2026-09-19-thesis-proposal-revised.md` | ✅ | **修订版开题报告**。含修订后的研究目的、预期效果与统计协议，是当前执行依据 |

立项时的原始开题报告见 `docs/08-参考资料/open-原始开题报告.md`，保留不变备查。

---

## 02-实验方案

| 文档 | 状态 | 说明 |
|---|---|---|
| `docs/02-实验方案/2026-09-23-决策记录-RAR指标与动作方式.md` | ✅ | **决策记录**：主指标改 `t≤0.3`（CV 0.08 vs 1.12）、动作改 RAR-Add（250→300）；含 gPINN 原文对照与量化依据 |
| `docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md` | ✅ | **当前实验方案**。阶段 0–4、门控规则、资源估算、负结果路线 |
| `docs/02-实验方案/2026-09-18-reproduction-protocol.md` | ✅ | 复现方案：L1/L2/L3 目标定义、前置核查、归因诊断 |
| `docs/02-实验方案/2026-09-14-next-experiment-plan.md` | ⚠️ | E1–E6 门槛方案，单 seed 判定已废止 |
| `docs/02-实验方案/2026-09-04-final-implementation-roadmap.md` | ⚠️ | 实施路线，单 seed 的 Gradient/RAR 贡献判定已失效 |
| `docs/02-实验方案/2026-09-08-propagation-error-mitigation-plan.md` | ⚠️ | 传播误差抑制方案。**方法定义部分仍有效**，执行顺序已废止 |

---

## 03-方法与实现

| 文档 | 状态 | 说明 |
|---|---|---|
| `docs/03-方法与实现/2026-09-19-unified-trainer-audit.md` | ✅ | **统一训练器审计**：两个训练器数学等价但浮点数值不等价（loss 相对差 1.55e-07），17 项逐条核对，训练器统一决策依据 |
| `docs/03-方法与实现/2026-09-03-complete-gradient-rar-sr-pinn-rk-plan.md` | ⚠️ | 完整研究方案。**第 3–9 节数学定义仍有效**（残差形式、固定质量损失、frozen teacher、G-all/G-final/G-risk、RAR 评分与多样性约束），实验设计部分已过时 |
| `docs/03-方法与实现/2026-09-03-n250-baseline-implementation-plan.md` | ⚠️ | n250 基线实施方案。配置继承、采样实现等技术细节有效，复现结论已失效 |

代码内的形式化定义见 `code/enhance_sr_pinn_rk/loss_function.md`（✅ 有效）。

---

## 04-实验结论

| 文档 | 状态 | 说明 |
|---|---|---|
| `docs/04-实验结论/2026-09-22-stage1.1-unified-baseline-5seed.md` | ✅ | **阶段 1.1 结果**：统一训练器基线 5 seed（均值 2.70e-2、CV 1.44、极差 19.79x），即正式统计基线；训练器差异的性质分析 |
| `docs/04-实验结论/2026-09-20-stage1a-alignment-verification.md` | ✅ | **阶段 1A 对齐验证结论**：训练器等价性（首步 loss 相对差 1.55e-07）、实测误差放大率约 10⁵、验证门槛修正 |
| `docs/04-实验结论/2026-09-16-c-final-r20-result-comparison.md` | ⚠️ | C-final-R20 结果对比。**第 5 节 RAR 选点漂移机制观测仍有效**，以 A250 为唯一锚点的对比结论已失效 |

多 seed 实验的执行记录见 `code/sr_pinn_rk/SEED_STUDY.md`（✅ 有效）。

---

## 05-方法学核查

核对文献到底说了什么，以及本文与原文的边界。

| 文档 | 状态 | 说明 |
|---|---|---|
| `docs/05-方法学核查/2026-09-19-seed-experiment-conclusions.md` | ✅ | **seed 实验结论**：自回归 PINN 初值敏感性的定量刻画（CV=1.48、极差 20.5 倍），由此作废的单 seed 结论清单，以及对课题的影响 |
| `docs/05-方法学核查/2026-09-18-paper-seed-and-sampling-audit.md` | ✅ | 三篇论文的随机种子与取点方式核查。四类工作均未报告 seed，gPINN 是唯一给出误差棒的 |
| `docs/05-方法学核查/2026-09-10-wei-paper-reference-grid-audit.md` | 📌 | 韦昌论文参考网格与采样设置核对 |
| `docs/05-方法学核查/2026-09-08-original-gpinn-rar-problem-analysis.md` | 📌 | gPINN / RAR 原论文边界梳理与迁移差异 |
| `docs/05-方法学核查/2026-09-03-gradient-rar-sr-pinn-rk-implementation-audit.md` | 📌 | 系统性实现审查，识别 13 类问题。所指问题多已修复，但审查是后续所有修正的起点 |

---

## 06-汇报材料

| 文档 | 状态 | 说明 |
|---|---|---|
| `docs/06-汇报材料/2026-09-22-stage1.1-conclusions-and-briefing.md` | ✅ | **阶段 1.1 结论与汇报要点**：实验说明了什么、结论、对开题报告的影响、向导师汇报的口径与请示问题 |
| `docs/06-汇报材料/2026-09-18-progress-report-for-advisor.md` | ✅ | 导师汇报精简版（进度/已完成/问题/计划） |
| `docs/06-汇报材料/2026-09-18-progress-report-detailed-appendix.md` | ✅ | 同上技术细节附录（完整数据表与推导过程） |

---

## 07-项目状态

**此目录整体已过时**，因预实验推翻了其状态描述与结论，仅作历史存档。

| 文档 | 状态 | 说明 |
|---|---|---|
| `docs/07-项目状态/plan.md` | ⚠️ | 五阶段开发计划。阶段四标记为"未完成"，实际已完成；未包含随机性与统计评估内容 |
| `docs/07-项目状态/baseline.md` | ⚠️ | 各阶段基线与结果记录。称 SR-PINN-RK"尚未运行"，实际已完成；数值均为单次运行 |
| `docs/07-项目状态/actions.md` | ⚠️ | 任务清单与当前阻塞。工作重心已从连续时间 PINN 转移 |
| `docs/07-项目状态/2026-09-19-cleanup-list-final.md` | 📌 | 实验数据清理明细（已执行，释放 60 MB）。记录保留与删除清单及理由，供追溯 |

**当前状态请以 `docs/06-汇报材料/` 的进度汇报为准。**

---

## 08-参考资料

原始资料与文献，长期有效。

| 文档 | 状态 | 说明 |
|---|---|---|
| `docs/08-参考资料/open-原始开题报告.md` | 📚 | **立项时的原始开题报告**，保留不变。执行依据见 01 目录的修订版 |
| `docs/08-参考资料/study-文献学习清单.md` | 📚 | 文献学习清单与阅读重点 |
| `docs/08-参考资料/Implementation-steps-开发实施步骤.md` | 📚 | 开发实施步骤，方法层面有效 |
| `docs/08-参考资料/architecture-系统架构.html` | 📚 | 各阶段架构图与系统设计说明 |
| `docs/08-参考资料/韦昌-SR-PINN-RK-2024.pdf` | 📚 | 基线论文 PDF 原件 |
| `docs/08-参考资料/paper_weichang-论文全文.txt` | 📚 | 同上，文本抽取版（便于检索） |
| `docs/08-参考资料/gPINN-Yu-2022.pdf` | 📚 | 梯度增强 PINN 论文 PDF 原件 |

---

## 为什么有过时文档

上述 ⚠️ 文档的结论大多建立在**单次运行（seed 42）**的精度比较上。2026-09-18/19 的实测显示：

```text
5 个随机种子的最大相对误差: 4.60e-3 / 4.77e-3 / 9.43e-3 / 1.72e-2 / 9.44e-2
均值 = 2.61e-2,  标准差 = 3.85e-2
变异系数 = 1.48,  极差 = 20.5 倍

而待检验的方法改进量级: 1e-4 ~ 1e-5（视口径而定）
                        →  噪声是信号的 136 ~ 1256 倍
```

因此这些文档中"某方法优于某方法 X%"的表述**全部不具备统计意义**。

**注意**：过时文档的**方法定义部分仍然有效**，失效的只是其实验结论与执行顺序。每个过时文档顶部的横幅写明了具体失效点与替代文档。

**处理原则**：加标记而不删除，保留完整推理链，便于追溯判断的形成过程。

---

## 快速上手

### 了解课题现状（10 分钟）

1. `docs/06-汇报材料/2026-09-18-progress-report-for-advisor.md`
2. `docs/05-方法学核查/2026-09-19-seed-experiment-conclusions.md` — **为什么所有单 seed 结论都作废**
3. 本文件

### 接手继续做实验（30 分钟）

1. `docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md`
2. `code/sr_pinn_rk/SEED_STUDY.md`
3. `docs/02-实验方案/2026-09-18-reproduction-protocol.md`

### 写论文（1 小时）

1. `docs/01-课题定义/2026-09-19-thesis-proposal-revised.md`
2. `docs/05-方法学核查/2026-09-18-paper-seed-and-sampling-audit.md`
3. `docs/03-方法与实现/2026-09-03-complete-gradient-rar-sr-pinn-rk-plan.md`（**只取第 3–9 节数学定义**）
4. `code/enhance_sr_pinn_rk/loss_function.md`

### 查某个历史判断的来龙去脉

1. `docs/05-方法学核查/2026-09-03-gradient-rar-sr-pinn-rk-implementation-audit.md`（13 类问题的起点）
2. 各过时文档顶部的废弃横幅（写明失效原因）

---

## 相关文件（代码目录内）

| 位置 | 内容 |
|---|---|
| `code/enhance_sr_pinn_rk/README.md` | 增强实验的配置清单与运行说明 |
| `code/enhance_sr_pinn_rk/loss_function.md` | 损失函数与 RAR 的形式化定义 |
| `code/sr_pinn_rk/SEED_STUDY.md` | 多 seed 实验方案与执行记录 |
| `code/sr_pinn_rk/README.md` | 基线目录说明 |
| `code/common_tf/data/references/build_burgers_reference.py` | 高精度参考解的构造脚本 |
| `code/common_tf/data/references/burgers_shock.mat` | 论文所用公开基准解 |
| `code/common_tf/data/references/burgers_shock_high_accuracy.npz` | 独立构造的高精度参考解 |

---

## 维护约定

1. **根目录不放文档**，所有 Markdown 与 HTML 归入本目录的分类子目录；
2. **新增结论性文档时**，须在本文件的对应类别登记；
3. **推翻旧结论时**，在旧文档顶部加废弃横幅（写明失效点与替代文档），**不删除原文**，保留推理链；
4. **单次运行的结果不得作为结论**，需配对多 seed 支撑；
5. **误差须双口径报告**（论文式(16) 与聚合口径），二者可能给出相反结论；
6. 文件名统一使用 `YYYY-MM-DD-主题.md` 格式；参考资料可用 `主题-说明.md` 格式（此处为命名规则示例，非实际路径）。
