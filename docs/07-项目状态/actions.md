# Actions

> ⚠️ **本文件的状态描述已过时，仅作历史记录。** （标记于 2026-09-19）
>
> 过时之处："当前阻塞"称阶段一误差未达论文的 6.7e-4；实际工作重心已从连续时间 PINN
> 转到 SR-PINN-RK 及其增强，且引入了原文未涉及的随机性与统计评估问题。
>
> 当前有效方案：`docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md`

## 当前状态

1. 已完成阶段架构文档：`docs/08-参考资料/architecture-系统架构.html`。
2. 已完成公共 TensorFlow 基础模块：
   - `code/common_tf/src/data/problems.py`
   - `code/common_tf/src/models/mlp.py`
   - `code/common_tf/src/models/rk.py`
   - `code/common_tf/src/optim/lbfgsb.py`
   - `code/common_tf/src/utils/io.py`
   - `code/common_tf/src/utils/metrics.py`
3. 已建立四个阶段目录：
   - `code/pinn`
   - `code/pinn_rk`
   - `code/sr_pinn_rk`
   - `code/enhance_sr_pinn_rk`
4. 已建立初始配置：
   - `code/pinn/configs/burgers_placeholder.yaml`
   - `code/pinn_rk/configs/allen_cahn_single_step.yaml`
   - `code/sr_pinn_rk/configs/allen_cahn_q50.yaml`
   - `code/sr_pinn_rk/configs/burgers_q50.yaml`
   - `code/enhance_sr_pinn_rk/configs/allen_cahn_full_placeholder.yaml`
5. 已完成阶段一当前版本训练，结果目录为 `code/pinn/outputs/burgers_continuous`。
6. 阶段一、阶段二、阶段三的正式训练必须先核对论文实验配置。
7. 已生成阶段一图像：
   - `prediction_heatmaps.png`
   - `time_relative_l2_error.png`
8. 已完成阶段二 Allen-Cahn 单步源码级核对，并切换到专用训练入口。
9. 当前保留的阶段一最优结果：
   - `relative_l2_error = 0.002058279722448542`
   - `endpoint_relative_l2_error = 0.0036409345247753696`
   - `max_absolute_error = 0.0176899597246839`

## 下一步执行顺序

1. 跑阶段二 Allen-Cahn 单步 PINN-RK 正式实验。
2. 检查阶段二最终时刻相对误差和模型文件。
3. 跑阶段三 Allen-Cahn `q=50` SR-PINN-RK 正式实验。
4. 跑阶段三 Burgers `q=50` SR-PINN-RK 正式实验。
5. 实现阶段四增强模型。

## 当前代码位置

1. 公共模块：`code/common_tf/src`
2. 连续时间 PINN：`code/pinn`
3. 离散时间 PINN-RK：`code/pinn_rk`
4. SR-PINN-RK：`code/sr_pinn_rk`
5. 增强 SR-PINN-RK：`code/enhance_sr_pinn_rk`

## 当前阻塞

1. 阶段一当前保留误差 `0.002058279722448542`，尚未达到论文 Burgers 结果 `6.7e-4`。
