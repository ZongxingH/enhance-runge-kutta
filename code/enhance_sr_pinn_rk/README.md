# Enhanced SR-PINN-RK：固定 250 点实验

> ⚠️ **数据状态（2026-09-19）**
>
> 本目录下 seed 42 的 7 组增强实验产物中，**6 组已按清理清单删除**
> （`gradient_final`、`random_replace`、`rar_replace50`、`rar_replace_500_800`、
> `gfinal_rar_replace`、`rar_final_replace`），**仅保留 `rar_replace`**——它的 RAR 选点
> 空间分布是当前唯一不受种子方差影响的正面证据。
>
> **本文件描述的对照组矩阵及其结论已作废**：它们全部基于单 seed（seed 42），
> 而实测种子间变异系数为 0.66，该量级的差异无法与抽样噪声区分。
> 配置 `*.yaml` 全部保留，可用于重新运行。
>
> 当前有效方案见 `docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md`；
> 清理明细见 `docs/07-项目状态/2026-09-19-cleanup-list-final.md`。
>
> **2026-09-23 二次修订（作废了当天早些时候的判断）**
>
> 当天早些时候写过两条，**现均已作废**：
> ① "Replace 模式有机制缺陷 → 正式主线改为 RAR-Add"；
> ② "RAR-Add（250→300）+ 残差阈值触发"。
>
> **作废理由**：
> - 换点确实会让损失跳升（C250 的 16 次换点跳升 1.15–2.74 倍），但主因是**换点后剩余 Adam 步数不够**：
>   C250 第 1000 步那次后面剩 0 步。**仍在 Replace 模式下**把触发点挪到第 300、600 步后，
>   seed 42 全程均值从 +0.14% 变成 **−3.63%**，是当时唯一超过基线的配置。
> - `reset_each_interval: true` 使点集不跨区间累积，`max_points` 是**每区间**上限，
>   所以"250→300 累计"的说法本身不成立（源码 `run_enhanced_sr_train.py:1071`）。
> - 诊断 C 已否决全局残差阈值方案。
>
> **现行正式主线 = Replace + 触发点 300/600（"改进RAR"）**，逐字段定义见
> `loss_function.md` 第 3.3 节。RAR-Add 降为备选（配置已备、从未正式运行）。
> 现状与待办见 `docs/02-实验方案/2026-09-23-已跑实验与待跑实验.md`；
> 归因分析见 `docs/04-实验结论/2026-09-23-激波处采样与拟合能力归因.md`。

本目录保存增强实验。论文基线 A250 位于：

```text
code/sr_pinn_rk/outputs/burgers_q50_seed42_n250
```

该目录及对应配置保持只读，不复制、不重跑、不修改。

（历史归档 `archive/2026-09-04_previous_experiments/` 已于 2026-09-19 删除，
其方法学问题见 `docs/05-方法学核查/2026-09-03-gradient-rar-sr-pinn-rk-implementation-audit.md`。）

## 正式对照组（⚠️ 已作废，见上方数据状态说明）

| 组别 | 配置 | Gradient | 采样 |
|---|---|---|---|
| A250 | `code/sr_pinn_rk/configs/burgers_q50_seed42_n250.yaml` | 关闭 | 固定 250（已完成） |
| B250 | `burgers_q50_seed42_n250_gradient_final.yaml` | G-final | 固定 250 |
| R250 | `burgers_q50_seed42_n250_random_replace.yaml` | 关闭 | Random-Replace，恒定 250 |
| C250 | `burgers_q50_seed42_n250_rar_replace.yaml` | 关闭 | RAR-Replace，恒定 250 |
| C250-R50 | `burgers_q50_seed42_n250_rar_replace50.yaml` | 关闭 | 每区间累计替换 50，恒定 250 |
| C250-500-800 | `burgers_q50_seed42_n250_rar_replace_500_800.yaml` | 关闭 | RAR-Replace，第 500/800 步替换 |
| D250 | `burgers_q50_seed42_n250_gfinal_rar_replace.yaml` | G-final | RAR-Replace，恒定 250 |

所有正式配置与 A250 使用相同的 Burgers 数据、`q=50`、250 个初始点、网络、seed、Adam 和 L-BFGS 预算。Gradient 仅用于 Adam；主矩阵 RAR 在 Adam 第 500、1000 步替换 10 点，进入 L-BFGS 后固定点集。

`C250-500-800` 是 C250 的触发时机消融：只把第二次替换从第 1000 步提前到第 800 步，并为第二批新点保留 200 个 Adam step。它通过 seed alias 复用原 C250 第二次替换的候选池，避免同时改变候选样本。

`C250-R50` 是替换强度消融：保持原 C250 的第 500、1000 步调度，只把每次替换量从 10 增至 25，因此每区间累计执行 50 次替换操作，总点数仍为 250。

## 先验证实现

激活 `tf-env` 后，在仓库根目录执行：

```bash
python -m unittest discover -s code/enhance_sr_pinn_rk/tests -p 'test_*.py' -v
```

测试不会启动正式训练，主要检查基线参数继承、消融开关、恒定点预算和最小间距约束。

## 串行运行

机器资源有限，禁止同时启动多个 TensorFlow 训练进程。按以下顺序逐个运行，每条命令完成后再执行下一条：

```bash
python code/enhance_sr_pinn_rk/src/experiments/run_train.py --config code/enhance_sr_pinn_rk/configs/burgers_q50_seed42_n250_gradient_final.yaml

python code/enhance_sr_pinn_rk/src/experiments/run_train.py --config code/enhance_sr_pinn_rk/configs/burgers_q50_seed42_n250_random_replace.yaml

python code/enhance_sr_pinn_rk/src/experiments/run_train.py --config code/enhance_sr_pinn_rk/configs/burgers_q50_seed42_n250_rar_replace.yaml

python code/enhance_sr_pinn_rk/src/experiments/run_train.py --config code/enhance_sr_pinn_rk/configs/burgers_q50_seed42_n250_rar_replace50.yaml

python code/enhance_sr_pinn_rk/src/experiments/run_train.py --config code/enhance_sr_pinn_rk/configs/burgers_q50_seed42_n250_rar_replace_500_800.yaml

python code/enhance_sr_pinn_rk/src/experiments/run_train.py --config code/enhance_sr_pinn_rk/configs/burgers_q50_seed42_n250_gfinal_rar_replace.yaml
```

每 100 个 Adam step 保存一次恢复点。若触发内存软阈值，程序会先保存再退出；释放其他程序占用后，重新执行同一条命令即可继续。若操作系统直接 OOM kill，则从最近一次 100-step checkpoint 继续。L-BFGS-B 无法保存曲率历史，中断后会从当前权重重建，并在结果中标记 `lbfgs_restarted=true`；这种运行不进入正式统计。

默认内存软阈值为 12000 MB。若本机可用内存明显少于此值，应在尚未启动实验前统一调低相关配置中的 `resources.memory_soft_limit_mb`；同一组开始后不要中途改变实验参数。

在当前机器上的真实规模启动测试中，`q=50、n=250` 的 G-final 单个 Adam step 峰值约 4.37 GB；5000 个 RAR 候选按 128 分块完成一次替换时，整进程峰值约 4.65 GB。两条路径均未触发 12 GB 软阈值。该数据只用于确认能够启动，不替代完整实验的最终峰值记录。

## 汇总结果

六组全部完成后执行：

```bash
python code/enhance_sr_pinn_rk/src/experiments/compare_ablation.py
```

输出保存到：

```text
code/enhance_sr_pinn_rk/outputs/ablation_comparison/summary.json
code/enhance_sr_pinn_rk/outputs/ablation_comparison/summary.csv
```

实验未全部完成时，可使用 `--allow-missing` 查看阶段性结果。汇总工具会重新从 `prediction.npy` 和 `reference.npy` 计算全部误差，并计算 A/B/C/D 的对数交互项。

## 输出和恢复文件

每组输出包含解析后的配置、JSONL 训练轨迹、预测、参考解、评价指标、RAR 事件和模型权重。`checkpoints/runtime_state.npz` 表示尚未完成且可恢复；`checkpoints/completed.json` 表示已经完成。为避免覆盖正式结果，已完成目录不会被同名训练静默覆盖。

## 传播导向实验

原 A/B/C/D 矩阵完成后，传播导向实验使用以下配置：

| 阶段 | P2 配置 | P5 配置 |
|---|---|---|
| `t=0.6` 筛选 | `burgers_q50_seed42_n250_p2_screen_t06.yaml` | `burgers_q50_seed42_n250_p5_screen_t06.yaml` |
| P 完整 | `burgers_q50_seed42_n250_p2.yaml` | `burgers_q50_seed42_n250_p5.yaml` |
| PR | `burgers_q50_seed42_n250_p2_rar_final.yaml` | `burgers_q50_seed42_n250_p5_rar_final.yaml` |
| PG-early | `burgers_q50_seed42_n250_p2_gradient_early.yaml` | `burgers_q50_seed42_n250_p5_gradient_early.yaml` |
| PGR | `burgers_q50_seed42_n250_p2_gradient_early_rar_final.yaml` | `burgers_q50_seed42_n250_p5_gradient_early_rar_final.yaml` |

独立的 final-score RAR 配置为 `burgers_q50_seed42_n250_rar_final_replace.yaml`。它只把 C20 的 RAR score 从 `all_rms` 改为 `final`。

先串行运行 C-final、P2-screen、P5-screen。完成后执行：

```bash
python code/enhance_sr_pinn_rk/src/experiments/compare_propagation.py
```

根据筛选结果只选择 P2 或 P5 中的一条分支。不要同时无条件运行两套完整 P/PR/PG/PGR。PG/PGR 的 Gradient 仅在 interval 0、1、2启用，interval 3–7 自动关闭；RAR仍可按配置继续运行。
