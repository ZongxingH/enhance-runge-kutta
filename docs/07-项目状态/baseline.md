# Baseline

> ⚠️ **本文件的状态描述已过时，仅作历史记录。** （标记于 2026-09-19）
>
> 过时之处：正文称 SR-PINN-RK"实验尚未运行"、增强模型"梯度增强与 RAR 逻辑未实现"；
> 实际均已完成。另需注意：本文件中的误差数值为单次运行结果，后续实测显示
> 随机种子导致的方差（变异系数 0.66）远大于文件中所比较的差异量级。
>
> 当前有效方案：`docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md`

## 结果状态

当前已保留阶段一结果，目录为 `code/pinn/outputs/burgers_continuous`。

## PINN

连续时间 PINN 用作基础实验。

状态：已完成当前版本 Burgers 训练、评估和绘图，结果已归档。

当前结果：

1. 方程：Burgers。
2. 输入：`[x, t]`。
3. 输出：`u(x,t)`。
4. 损失：初值损失 + 边界损失 + PDE 残差损失。
5. 当前保留基线优化：`L-BFGS-B`。
6. `relative_l2_error = 0.002058279722448542`
7. `endpoint_relative_l2_error = 0.0036409345247753696`
8. `max_absolute_error = 0.0176899597246839`
9. 图像文件：
   - `prediction_heatmaps.png`
   - `time_relative_l2_error.png`
10. 与论文 Burgers 目标 `6.7e-4` 的差值为 `0.001388279722448542`。
11. 当前误差约为论文结果的 `3.07205928723663` 倍。
12. 当前实现除 `TF1.x -> TF2.16.2` 迁移外，主要实验配置已按论文口径收齐；当前保留基线未使用 `Adam` 预热。

## PINN-RK

离散时间 PINN-RK 用作单步实验。

状态：Allen-Cahn 单步源码级实现已完成，实验尚未运行。

Allen-Cahn 默认设置：

1. `q = 100`
2. 网络结构：`1 -> 200 -> 200 -> 200 -> 200 -> 101`
3. 快照区间：`t = 0.1 -> 0.9`
4. 初值采样：`N = 200`
5. 边界点：`x = -1, 1`
6. 损失：`SSE_n + periodic value loss + periodic derivative loss`
7. 优化：`Adam 10000 + L-BFGS-B 50000`
8. IRK 权重文件：`code/common_tf/data/references/Butcher_IRK100.txt`

## SR-PINN-RK

SR-PINN-RK 用作主基线。

状态：公共训练入口和 `q=50` 配置已建立，实验尚未运行。

Allen-Cahn 默认设置：

1. `q = 50`
2. 网络结构：`1 -> 50 -> 50 -> 50 -> 51`
3. 可训练参数量：`7750`
4. 自回归：7 次自回归、8 个训练区间
5. 初始区间：`Adam 5000 + L-BFGS-B 5000`
6. 后续区间：`Adam 1000 + L-BFGS-B 1700`

Burgers 默认设置：

1. `q = 50`
2. 网络结构：`1 -> 50 -> 50 -> 50 -> 51`
3. 自回归：7 次自回归、8 个训练区间
4. 初始区间：`Adam 1000 + L-BFGS-B 1700`
5. 后续区间：`Adam 1000 + L-BFGS-B 350`

## Enhanced SR-PINN-RK

增强模型用于消融实验。

状态：目录和配置占位文件已建立，梯度增强与 RAR 逻辑未实现。

实验分组：

1. `baseline`
2. `grad`
3. `rar`
4. `full`
