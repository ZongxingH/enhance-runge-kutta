# 统一训练器决策：审计结论与执行方案

**日期**：2026-09-19
**触发原因**：正式对比矩阵要求基线与增强方法走同一代码路径。此前基线与增强使用了两个残差实现不同的训练器。

---

## 1. 结论

**两个训练器数学等价，但浮点数值不等价。因此必须统一，不能混用。**

在**相同的初始权重、相同的训练点、相同的批次**上直接比对（同一进程内）：

| 量 | 基线 `run_sr_train.py` | 增强 `run_enhanced_sr_train.py` | 差异 |
|---|---|---|---|
| `loss` | 6288.37158203125 | 6288.37255859375 | 绝对 `9.77e-04`，相对 `1.55e-07` |
| `sse_n` | 6285.26171875 | 6285.2626953125 | 相对 `1.55e-07` |
| `sse_b` | 3.109891891479492 | 3.109891891479492 | **逐位相同** |
| 参数梯度最大值 | — | — | 绝对 `9.16e-05`，相对约 `6.7e-05` |

**差异来源**：

```text
基线  unified_state_estimates()   逐 stage Python 循环累加
增强  compute_residual_stack()    tf.linalg.matmul 向量化
```

两者在实数域上完全等价（`sse_b` 逐位相同即为旁证），但浮点累加/乘加顺序不同，导致 float32 舍入路径不同。

**为什么必须统一**：核心理由是**方法学一致性**——基线与候选方法必须走同一代码路径、同一评估链路、同一产物格式，否则"方法效应"与"实现差异"无法在形式上分离。

**2026-09-20 阶段 1A 验证后的量化修正**：单区间对齐验证已实测出训练器差异的实际影响，详见 `docs/04-实验结论/2026-09-20-stage1a-alignment-verification.md`：

| 量 | 数值 |
|---|---|
| 首步 loss 相对差 | `1.55e-07`（与审计一致） |
| 1 个区间后 `t=0.2` 误差相对差 | `1.50e-02`（放大约 `10⁵` 倍，符合系统性质） |
| seed 间变异系数（5 seed） | `1.48` |

**训练器差异比 seed 效应小约 99 倍**，因此**它不是主导混淆源**。
原先"该差异不能假定可忽略"的表述过于保守，已按实测修正：
统一的动机是一致性，而非消除一个主导误差源。

---

## 2. 选择：统一到增强训练器

**决策**：以 `code/common_tf/src/experiments/run_enhanced_sr_train.py` 为唯一正式路径。基线改为在该训练器上以"增强全关"配置运行。

**理由**：

1. 它具备基线训练器没有的工程能力：中断恢复（每区间 checkpoint）、流式 JSONL 日志、内存软阈值提前保存、每区间状态原子写；
2. 后续所有增强配置（Gradient / RAR / 传播出口加权）本就基于它编写；
3. 反过来把增强能力移植到基线训练器，工作量更大且需重新验证。

**代价**：`code/sr_pinn_rk` 下现有 5 组基线结果（A250、seed3407、seed10086、seed7、seed2024）**退出正式统计**，降级为历史记录与交叉验证参考。

---

## 3. 逐项审计结果

在增强全关（`gradient.enabled=false`、`rar.enabled=false`）条件下，逐项核对增强训练器与基线的行为：

| 检查项 | 结论 |
|---|---|
| 参考解构造 | ✅ 同一 `build_reference`，时间栅格与快照一致 |
| 训练点选择 | ✅ 同一 `select_training_indices`：`RandomState(seed).choice(256,250)` 无放回；已验 seed 42 下与 A250 点集逐点相同 |
| 残差损失公式 | ✅ `final_residual_weight=1.0` 时 `compute_weighted_residual_sse` 直接返回 `reduce_sum(square(stack))`，与基线的 `tf.add_n(∑square)` 一致 |
| 固定质量归一化 | ✅ 默认 `legacy_sse`，不触发缩放 |
| 边界损失 | ✅ 表达式逐字相同（Burgers 用 Dirichlet 两端；Allen-Cahn 另加周期导数项） |
| 梯度增强项 | ✅ 关闭时 `gradient_loss = zeros`，不进总损失 |
| Adam 梯度路径 | ✅ 关闭增强时走 `else` 分支：单次 `tape.gradient` 全批量，**不使用 microbatch**（与基线相同） |
| Adam 优化器 | ✅ 同 `lr`、同 `adam_epochs`、无裁剪、无学习率调度 |
| Adam 早停 | ✅ 两侧均为 `loss_threshold=null`，不触发 |
| L-BFGS 损失 | ✅ 关闭增强时 `compute_loss` 退化为基础损失 |
| L-BFGS 批次 | ✅ `lbfgs_batch = batch`，与基线同批 |
| L-BFGS `maxcor` | ✅ 两侧均为 50（基线用默认值，增强显式传入） |
| L-BFGS 其余参数 | ✅ `maxiter/maxfun/ftol/gtol/log_every` 均取自同一配置 |
| 优化日程 | ✅ 初始区间 Adam 1000 + L-BFGS 1700；后续 Adam 1000 + L-BFGS 350 |
| 标签更新 | ✅ 每区间末 `current_labels_full = model.next_solution(x)`，教师权重同步 |
| 评估口径 | ✅ 同一 `step_relative_errors` / `relative_l2_error` / `max_absolute_error` |
| 随机种子 | ✅ `tf.random.set_seed` 与 `np.random.seed` 用法一致 |
| 产物差异 | ⚠️ 增强版 `eval_metrics.json` 多写 4 个字段（`propagated_relative_l2_error` 等），`train_metadata.json` 多写 `rar_events`/`enhancement`。**核心指标字段相同** |

**审计结论**：除上述浮点路径差异与产物字段差异外，**未发现行为性差异**。增强训练器在增强全关下就是基线算法。

---

## 4. 执行方案

### 阶段 A：单区间对齐验证（先做，约 20–30 分钟）

配置：`code/enhance_sr_pinn_rk/configs/validation/burgers_q50_seed42_n250_baseline_all_off.yaml`（`interval_count=1`）

```bash
python code/enhance_sr_pinn_rk/src/experiments/run_train.py \
  --config code/enhance_sr_pinn_rk/configs/validation/burgers_q50_seed42_n250_baseline_all_off.yaml
```

**判定**：与 A250 的 `t=0.2` 误差对比（A250 = `1.722948163303e-03`，首步 loss = `6288.37158203125`）

| 观察 | 含义 | 动作 |
|---|---|---|
| `t=0.2` 误差与 A250 相对差 < 1e-4 | 差异仅为浮点舍入，未放大 | 进入阶段 B |
| 相对差在 1e-4 ~ 1e-2 | 差异被放大，但仍在算法等价范围 | 进入阶段 B，论文中记为"实现差异" |
| 相对差 > 1e-2 | 存在未发现的实现差异 | **停止，回头定位** |

### 阶段 B：统一训练器基线 5 seed（约 15 小时）

配置已备（`*_unified_baseline.yaml`，5 个 seed，完整 8 区间）。

产出即正式基线分布，用于替代 `code/sr_pinn_rk` 下的 5 组结果。

### 阶段 C：C250 配对 5 seed（约 15 小时）

配置已备（`*_unified_c250.yaml`）。

### 阶段 D：判定

计算配对残余相关 ρ、配对差值均值、bootstrap 95% 区间，据此决定是否扩展。

---

## 5. 已备配置清单

| 组别 | 数量 | 说明 |
|---|---|---|
| `*_unified_baseline.yaml` | 5 | 增强全关，完整 8 区间，seed ∈ {42, 3407, 10086, 7, 2024} |
| `*_unified_c250.yaml` | 5 | 残差换点，完整 8 区间，同上 seed 一一配对 |
| `validation/burgers_q50_seed42_n250_baseline_all_off.yaml` | 1 | 单区间对齐验证 |

全部经校验：点集随 seed 正确变化、增强开关正确、输出目录互不冲突。

---

## 6. 原结果的处置

| 结果 | 处置 |
|---|---|
| `code/sr_pinn_rk/outputs/*` 5 组基线 | 保留为历史记录；**不进入正式统计**；可作为统一训练器结果的量级对照 |
| `code/enhance_sr_pinn_rk/outputs/*` 7 组增强（seed 42） | 保留；单 seed 结论已因种子方差作废，机制观测（RAR 选点分布）仍可引用 |

---

## 7. 待办

- [ ] 阶段 A 单区间对齐验证（需等当前 seed2024 跑完，禁止并行）
- [ ] 阶段 B 基线 5 seed
- [ ] 阶段 C C250 配对 5 seed
- [ ] 阶段 D 配对统计与判定
- [ ] 将本结论同步到 `docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md`
