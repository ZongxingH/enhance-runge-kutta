# 原研究方向归档

**归档日期**：2026-10-19  
**原方向**：基于梯度增强的 Runge-Kutta 自回归 PINN 求解含时偏微分方程  
**归档原因**：研究主线调整为“误差传播机制、关键区间梯度增强与局部理论分析”。

## 归档原则

1. 旧方向专属的 RAR、自适应采样、联合方法配置、实验结果和方案文档移动到本目录；
2. 基线、teacher/phase/exact 机制实验、正式梯度 A/B、公共训练器和新方向会复用的 checkpoint 保留在原路径；
3. 本次只移动文件，不删除实验产物；
4. 归档产物仍可通过本目录中的相对路径恢复或复算。

## 目录说明

| 目录 | 内容 |
|---|---|
| `01-topic/` | 原方向旧版开题报告 |
| `02-plan/` | 原方向实验方案、RAR 计划和旧执行计划 |
| `03-method/` | 原方向梯度/RAR 组合实现方案 |
| `04-results/` | RAR/采样相关历史结果 |
| `05-audit/` | RAR 与旧实现审计、gPINN/RAR 问题分析 |
| `06-briefing/` | 原方向阶段汇报和旧进度材料 |
| `code-configs/` | RAR、采样和联合方法配置 |
| `code-outputs/` | RAR、采样和作废随机初始化实验产物 |

## 保留在当前路径的可复用内容

- `code/enhance_sr_pinn_rk/src/`：统一训练器和实验脚本；
- `code/enhance_sr_pinn_rk/configs/formal_gradient/`：正式梯度 A/B 配置；
- `code/enhance_sr_pinn_rk/outputs/formal_gradient/`：正式梯度 A/B 产物；
- `code/enhance_sr_pinn_rk/outputs/validation/initial_condition/`：teacher/phase/exact/参数机制产物；
- `code/enhance_sr_pinn_rk/outputs/validation/gradient_chain/`：梯度链式验证产物；
- `code/enhance_sr_pinn_rk/outputs/*unified_baseline/`：基线和 checkpoint 母线；
- `docs/01-课题定义/2026-10-13-thesis-proposal-error-propagation-key-interval.md`：新方向开题报告；
- `docs/02-实验方案/2026-10-13-新开题方向后续实验执行计划.md`：新方向实验入口。

## 归档后新方向入口

```text
docs/01-课题定义/2026-10-13-thesis-proposal-error-propagation-key-interval.md
docs/02-实验方案/2026-10-13-新开题方向后续实验执行计划.md
```
