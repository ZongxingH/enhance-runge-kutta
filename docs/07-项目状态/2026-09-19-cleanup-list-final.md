# 实验数据清理清单（最终版）

**日期**：2026-09-19
**状态**：✅ **已于 2026-09-19 执行完毕**
**执行结果**：删除 12 个路径，`code/` 由 86 MB 降至 26 MB（释放 60 MB）
**用户决定**：① 删除清单全量执行；② 4 个 seed 结果保留整组；③ `rar_replace` 组保留
**说明**：本清单取代 2026-09-19 的初版候选清单（初版误将"历史 seed 结果"划为可删，已修正）

---

## 结论速览

| 处置 | 项目数 | 体积 |
|---|---|---|
| ✅ **保留** | 12 项 | 约 12.4 MB |
| ❌ **删除** | 5 组 | 约 62.6 MB |
| ⚠️ **待你定** | 2 项 | 11.6 MB |

清理后 `code/` 从 **85 MB → 约 22 MB**（若采纳"只留核心文件"则为约 10 MB）

---

## 一、✅ 保留清单

| # | 路径 | 体积 | 保留原因 |
|---|---|---|---|
| 1 | `code/common_tf/data/references/` | 1.5 MB | 基准解、高精度参考解、RK 系数表——全部实验的输入 |
| 2 | `code/common_tf/src/` | 0.1 MB | 公共模块源码 |
| 3 | `code/sr_pinn_rk/outputs/burgers_q50_seed42_n250/` | 3.4 MB | **A250**：阶段 A 单区间对齐比对的唯一参照 |
| 4 | `code/sr_pinn_rk/outputs/burgers_q50_seed3407_n250/` | 2.8 MB | **seed 研究证据**：变异系数 0.66 的来源之一 |
| 5 | `code/sr_pinn_rk/outputs/burgers_q50_seed10086_n250/` | 2.8 MB | 同上 |
| 6 | `code/sr_pinn_rk/outputs/burgers_q50_seed7_n250/` | 2.8 MB | 同上 |
| 7 | `code/sr_pinn_rk/outputs/burgers_q50_seed2024_n250/` | 运行中 | **禁止触碰** |
| 8 | `code/sr_pinn_rk/outputs/allen_cahn_q50_n200_seed31415/` | 8.1 MB | 阶段 4 跨 PDE 验证备用 |
| 9 | `code/pinn/outputs/burgers_continuous/` | 0.7 MB | 阶段一留档（论文用） |
| 10 | `code/pinn_rk/outputs/allen_cahn_single_step/` | 0 B | 阶段二留档（空目录） |
| 11 | `code/enhance_sr_pinn_rk/configs/*unified_*.yaml`、`configs/validation/*baseline_all_off.yaml` | 11 KB | **阶段 A/B/C 的全部配置** |
| 12 | `code/sr_pinn_rk/configs/`、`code/enhance_sr_pinn_rk/configs/` 其余配置 | ~30 KB | 纯文本，记录"跑过/计划过什么"，删除省不下空间 |

### 第 4–6 项为什么必须保留

这 3 组加 A250 构成 seed 研究的全部实测数据：

```text
seed 10086 : 4.6015e-3
seed 42    : 4.7716e-3   (A250)
seed 7     : 9.4327e-3
seed 3407  : 1.7225e-2
seed 2024  : 9.4419e-2   （2026-09-20 补完）

均值 = 2.6090e-2   标准差 = 3.8539e-2
变异系数 CV = 1.48   极差 = 20.5x
```

**以下结论全靠这 5 组支撑**，删除后无法核验：

1. 变异系数 1.48、极差 20.5 倍 —— 修订版开题报告"统计协议"整节的依据
2. "单 seed 结论不成立" —— 作废 8 组增强实验结论的唯一理由
3. "论文报告值落在本文分布内" —— 复现判定的依据
4. "信号比噪声弱 11 倍" —— 决定整个实验重设计的量化依据
5. 统一训练器跑完后的**交叉验证参照**（若方差不同，用于区分训练器效应与种子抽样效应）

---

## 二、❌ 删除清单

| # | 路径 | 体积 | 删除原因 |
|---|---|---|---|
| 1 | `code/enhance_sr_pinn_rk/archive/2026-09-04_previous_experiments/` | 25.0 MB | 最早一批探索，已被实现审查判定存在方法学问题（RAR 只按 stage 0 排序、点集聚簇间距低至 4e-7、阈值跨区间复用导致补点为 0） |
| 2 | `code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_gradient_final/` | 3.6 MB | 单 seed，结论因种子方差作废 |
| 3 | `code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_random_replace/` | 3.4 MB | 同上 |
| 4 | `code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_rar_replace/` | 3.4 MB | 同上（**见第五节，此项需你特别确认**） |
| 5 | `code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_rar_replace50/` | 3.4 MB | 同上 |
| 6 | `code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_rar_replace_500_800/` | 3.4 MB | 同上 |
| 7 | `code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_gfinal_rar_replace/` | 3.7 MB | 同上 |
| 8 | `code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_rar_final_replace/` | 4.7 MB | 同上 |
| 9 | `code/sr_pinn_rk/outputs/burgers_q50_seed42_n200/` | 2.8 MB | n200 早期探索，已被 n250 取代 |
| 10 | `code/sr_pinn_rk/outputs/burgers_q50_seed3407_n200/` | 2.8 MB | 同上 |
| 11 | `code/sr_pinn_rk/outputs/burgers_q50_seed10086_n200/` | 2.7 MB | 同上 |
| 12 | `code/sr_pinn_rk/outputs/burgers_q50_seed42_n250_repeat/` | 2.8 MB | **真冗余**：与 A250 逐位完全相同，重复存了一份 |
| 13 | `code/pinn_rk/outputs/allen_cahn_single_step_smoke/` | 0.8 MB | 冒烟测试产物，非正式实验 |

**删除小计：约 62.6 MB**

---

## 三、⚠️ 待你决定的两项

### 决定 1：4 个 seed 结果是否只留核心文件？

| 方案 | 内容 | 体积 |
|---|---|---|
| 保留整组 | 含 `train_history.json`（每组约 2.7 MB，占 96%） | 11.8 MB |
| **只留核心 4 件** | `eval_metrics.json` + `prediction.npy` + `reference.npy` + `x_grid.npy` | **156 KB** |

- **只留核心的影响**：误差数字仍可完整重算、曲线仍可重绘；仅丢失逐步 loss 轨迹（无法分析训练过程）
- **建议**：只留核心 4 件，省 11.6 MB

### 决定 2：增强实验的 `rar_replace` 组是否保留？

`code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_rar_replace/`（3.4 MB）

**它的特殊性**：该组的 **RAR 选点空间分布**是当前**唯一不受种子方差影响的正面证据**：

```text
RAR 换点   : 160 个新点全部落在 |x| < 0.13（激波层内）
随机换点   : 134/160 个新点落在 |x| > 0.15（激波层外）
```

该结论已写入修订版开题报告与汇报材料。删除后**无法重新核验**。

- **建议**：保留该组，或至少保留其 `train_history.jsonl` 中的 RAR 事件明细（约 100 KB，用 grep 提取）

---

## 四、执行后的目录结构

```text
code/                                    约 22 MB（当前 85 MB）
├── common_tf/
│   ├── data/references/                 基准解 + 高精度参考解 + RK 系数表
│   └── src/                             公共模块
├── pinn/outputs/burgers_continuous/     阶段一留档
├── pinn_rk/outputs/allen_cahn_single_step/
├── sr_pinn_rk/
│   ├── configs/                         全部保留
│   └── outputs/
│       ├── burgers_q50_seed42_n250/     ✅ A250（阶段 A 基准）
│       ├── burgers_q50_seed3407_n250/   ✅ seed 证据
│       ├── burgers_q50_seed10086_n250/  ✅ seed 证据
│       ├── burgers_q50_seed7_n250/      ✅ seed 证据
│       ├── burgers_q50_seed2024_n250/   ⚠️ 运行中
│       └── allen_cahn_q50_n200_seed31415/ ✅ 跨 PDE 备用
└── enhance_sr_pinn_rk/
    ├── configs/                         全部保留
    └── outputs/
        ├── burgers_q50_seed42_n250_rar_replace/   ⚠️ 见决定 2
        └── propagation_comparison/                汇总表
```

---

## 五、执行方式

确认后我将：

1. 打印精确的 `rm -rf` 目标清单，供你二次核对
2. 逐组删除，每删一组核对一次
3. 删除后重新统计 `code/` 体积
4. 更新 `docs/README.md` 与实验方案中引用了已删数据的段落（改为注明"数据已清理，数值见本清单"）
5. 本清单归档到 `docs/07-项目状态/`

---

## 六、请回复确认

请针对以下三项给出指示：

1. **删除清单（第二节 13 项，62.6 MB）** —— 全部执行？还是有要保留的？
2. **决定 1**：4 个 seed 保留整组（11.8 MB）还是只留核心 4 件（156 KB）？
3. **决定 2**：`rar_replace` 组保留还是删除？
