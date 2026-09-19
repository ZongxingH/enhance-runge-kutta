# 基于梯度增强与 RAR 的 SR-PINN-RK 完整研究与实现方案

> ⚠️ **本方案的实验设计部分已过时，方法定义部分仍有效。** （标记于 2026-09-19）
>
> 已过时：
> - 第 10 节的实验设计以单 seed 比较为基础，未包含配对统计协议；
> - 第 13 节虽提出"10 个共享 seed"的建议，但未量化所需种子数与变异系数，且后续执行未按此落实；
> - 第 16 节的 Gate 3/Gate 4 判定标准（"Gradient 至少在一个高 PDE 上跨 seed 改善"）未明确种子数，
>   在 CV=0.66 的条件下无法执行。
>
> 仍然有效：第 3–9 节的数学定义（残差形式、固定质量损失、frozen teacher、G-all/G-final/G-risk、
> RAR 评分与多样性约束）、第 12 节的指标体系、第 14 节的运行记录规范。
>
> 替代文档：`docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md`

## 1. 方案定位

本方案面向题目“基于梯度增强的 Runge-Kutta 自回归 PINN 求解含时偏微分方程”，目标不是对当前代码做局部修补，而是建立一套从数学定义、软件架构、数值验证、消融实验到论文证据均闭环的研究系统。

整个研究分为三层：

1. **严格参照层**：复现韦昌 SR-PINN-RK，并实现最接近 Yu 等人原始定义的 Gradient 与 RAR。
2. **方法创新层**：针对自回归传播误差，设计传播残差梯度与区间级自适应采样。
3. **证据层**：通过统一代码路径、因子实验、多随机种子、跨 PDE、等点数/等迭代/等时间比较，验证精度、稳定性和效率。

最终论文不应只有一个“增强模型”，而应清楚区分：

```text
SR-PINN-RK 基线
标准 Gradient 参照
传播导向 Gradient
标准 RAR 参照
区间级 RAR
最终 Gradient + RAR
```

## 2. 研究问题与假设

### 2.1 研究问题

建议将论文研究问题明确为：

- **RQ1**：RK 一致性残差的空间梯度约束能否降低 SR-PINN-RK 的单步预测误差？
- **RQ2**：直接约束最终传播残差，是否比约束全部 RK stage 残差更有利于抑制长时误差传播？
- **RQ3**：区间级 RAR 能否比固定采点和随机增点更有效地利用新增训练点？
- **RQ4**：Gradient 与 RAR 的联合效果是独立叠加、协同增强，还是相互干扰？
- **RQ5**：改进在 Burgers、Allen-Cahn 以及平滑 PDE 上是否具有一致性？
- **RQ6**：改进在相同点数、相同优化步数和相同运行时间下是否仍然成立？

### 2.2 可检验假设

- **H1**：标准 Gradient 约束降低局部残差粗糙度，但不保证所有任务上都降低最终解误差。
- **H2**：传播导向 Gradient 在后期自回归时间步上的效果优于全部-stage Gradient。
- **H3**：RAR 相比同数量随机增点，在高梯度 PDE 上产生更低误差。
- **H4**：D 组的误差低于 B、C，且其因子交互项显著为负时，才可以称为协同增强。
- **H5**：在平滑 PDE 上，增强方法不应显著破坏基线精度；否则说明方法过度面向激波问题。

## 3. 统一数学框架

### 3.1 SR-PINN-RK 基础残差

在区间 `[t_n, t_{n+1}]`，网络输出：

```text
U_θ(x) = [U_1(x), ..., U_q(x), U_f(x)]
```

其中 `U_f` 是传播到下一时刻的解。定义统一 RK 系数矩阵 `A*`，离散残差为：

```text
r_i(x) = U_i(x) + Δt Σ_j A*_{ij} N[U_j](x) - u_n(x)
```

残差向量：

```text
r(x) = [r_1(x), ..., r_q(x), r_f(x)]
```

### 3.2 固定质量的 RK 损失

韦昌方法使用 SSE；但 RAR 改变点数时，直接 SSE 会同时改变采样分布和残差项总权重。建议使用“固定质量”形式：

```text
L_RK = N_base × (q+1) × mean_{x∈S_n,i}(r_i(x)²)
```

当点数等于 `N_base` 时，它与原始 SSE 尺度一致；RAR 增点后，残差块总权重不随点数机械增大。这样可以把改进更明确地归因于采样分布，而不是损失权重变大。

边界损失继续按原论文定义，并单独记录：

```text
L_base = L_RK + L_boundary
```

同时保留 `legacy_sse` 模式用于严格复现，但正式增强实验统一使用 fixed-mass 形式。

## 4. 自回归标签函数：冻结 Teacher

### 4.1 当前插值方案的问题

目前上一时刻预测只保存在参考网格上，连续 RAR 点及 `x±ε` 的标签通过线性插值获得。这会引入：

- 标签值插值误差；
- 标签导数为分段常数；
- 网格节点附近导数不连续；
- Gradient 结果依赖参考网格密度；
- 边界中心差分会访问域外。

### 4.2 完整方案

每个区间结束后保存两个网络状态：

```text
student_n: 继续用于下一段 warm start
teacher_n: 冻结副本，仅用于定义下一段 u_n(x)
```

下一段对任意连续坐标直接计算：

```text
u_n(x)     = stop_gradient(teacher_n.next_solution(x))
u_n,x(x)   = stop_gradient(∂ teacher_n.next_solution(x) / ∂x)
```

这样：

- RAR 新点标签来自真实上一时刻网络函数，而不是网格插值；
- Gradient 可以正确减去 `u_n,x`；
- 参考解只用于评估，不进入未来区间训练；
- teacher 固定后，区间内训练目标保持确定。

初始区间若从 `t=0` 开始，直接使用解析初值及其导数；若为保持韦昌设置从 `t=0.1` 开始，则对该初始快照构建固定高精度三次样条，并显式提供值与导数。初始标签插值器必须冻结并写入运行清单。

## 5. Gradient 的完整设计

### 5.1 标准 Gradient 参照：G-all

这是最接近原始 gPINN 思想的离散 RK 版本：

```text
G_all = L_x² × mean_{x,i}[(∂r_i(x)/∂x)²]
L_G-all = L_base + λ_g G_all
```

其中：

```text
∂r_i/∂x = ∂U_i/∂x + Δt Σ_j A*_{ij} ∂N[U_j]/∂x - u_n,x
```

它回答“把原始 gPINN 迁移到离散 RK 残差是否有效”。

### 5.2 传播导向 Gradient：G-final

针对 SR-PINN-RK 的创新版本：

```text
G_final = L_x² × mean_x[(∂r_f(x)/∂x)²]
L_G-final = L_base + λ_g G_final
```

理论动机是 `U_f` 会成为下一时间区间的标签，`r_f` 的局部形状误差最直接进入传播链。

### 5.3 局部风险加权版本：G-risk

只有在 G-final 已经被证明有效后，再研究：

```text
w(x) = stopgrad((|r_f(x)| + ε)^p / mean((|r_f| + ε)^p))
G_risk = L_x² × mean_x[w(x)(∂r_f/∂x)²]
```

比较 `p=0, 0.5, 1`。`p=0` 即无加权。不要默认认定残差加权有效。

### 5.4 权重策略

主实验使用固定 `λ_g`，以保证目标函数含义清楚。建议在独立调参 seed 上搜索：

```text
λ_g ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}
```

选定后在所有正式 seed 和同类 PDE 上冻结。不能用每个测试 seed 的真实误差分别挑选最优权重。

当前 bounded-relative 形式作为可选对照，不作为默认，因为“损失值被限制在基础损失的 1%”并不等于“参数梯度贡献也被限制在 1%”。需要同时记录：

```text
||∇θ L_base||₂
||∇θ λ_g G||₂
cos(∇θ L_base, ∇θ G)
```

用来判断 Gradient 是辅助、冲突还是主导。

### 5.5 求导实现

正式实现使用自动微分解析构造 `r_x`：

- Burgers 需要 `u_x, u_xx, u_xxx`；
- Allen-Cahn 同样需要到三阶空间导数；
- 显式减去冻结 teacher 的 `u_n,x`；
- 使用向量化 `batch_jacobian` 或等价 JVP/VJP；
- 将固定 shape 的训练步封装为 `tf.function`，减少 retracing。

有限差分不作为正式训练默认，而作为数值正确性 oracle：

```text
autodiff r_x ≈ [r(x+ε)-r(x-ε)]/(2ε)
```

在内部点上验证随 `ε` 缩小时误差呈合理收敛趋势。

### 5.6 优化器一致性

第一套正式 Gradient 实验在 Adam 和 L-BFGS 中使用同一损失。随后单独消融：

```text
Adam + L-BFGS 全程启用
仅 Adam 启用
仅初始区间 L-BFGS 启用
```

不能把 optimizer policy 与 Gradient 定义捆绑为同一个实验因素。

## 6. RAR 的完整设计

### 6.1 RAR 评分函数

正式默认采用与完整 RK 损失一致的：

```text
s_rms(x) = sqrt(mean_i(r_i(x)²))
```

并比较：

```text
s_final(x) = |r_f(x)|
s_max(x)   = max_i |r_i(x)|
```

不得再默认使用 `r_1`。三种 score 的实验作用是：

- `all_rms`：完整物理一致性；
- `final`：传播风险导向；
- `max`：最坏 stage 导向。

### 6.2 候选点生成

每个区间创建可复现的低差异候选集：

```text
C_n = Sobol/LHS(N_candidate, seed_n)
```

建议主实验 `N_candidate=10000`，并做 `{2500, 5000, 10000, 20000}` 敏感性。候选点位于开域内部，边界条件由边界损失单独负责。

另建一个固定 monitor pool，用于比较每次 RAR 前后的平均/最大残差，避免停止阈值随随机候选集合波动。

### 6.3 多样性约束

top-m 采用贪心非极大值抑制：

```text
1. 选最高 score 点；
2. 删除与已有训练点或本批已选点距离小于 d_min 的候选；
3. 重复直到选满 m 或没有合法候选。
```

主参数：

```text
d_min = β × median_spacing(S_base)
β ∈ {0, 0.1, 0.25, 0.5}
```

默认从 `β=0.25` 开始，最终由覆盖率与误差共同确定。

### 6.4 区间生命周期

需要明确比较两种策略：

- `reset_each_interval=true`：每个区间从相同基础点开始，重新寻找当前困难区域；
- `accumulate_across_intervals=true`：保留历史困难区域。

预期 Burgers 激波位置较稳定时累积可能有效，Allen-Cahn 界面移动时重置可能更合理。该结论必须由实验得出，不能仅凭直觉固定。

### 6.5 RAR 停止机制

完整实现支持两种正式模式：

#### 固定预算模式

```text
每次增加 m 点，直到 N_max
```

用于最清楚的等最终点数比较。

#### 自适应停止模式

每个区间在 warm-up 后，用固定 monitor pool 校准：

```text
E_n = τ × mean_monitor_score_at_first_check
```

第一次校准后仍允许本次补点；之后当：

```text
mean_monitor_score <= E_n
```

或达到 `N_max` 时停止。`rar_state` 必须属于 interval state，不能跨区间复用。

比较：

```text
τ ∈ {0.1, 0.3, 0.5}
```

### 6.6 调度

对每个区间：

```text
初始化/重置点集
Adam warm-up
RAR score → 选点 → 继续 Adam
重复若干次
冻结训练集
L-BFGS
区间评估与 checkpoint
```

RAR 不在 L-BFGS 迭代内部改变点集。是否在 L-BFGS 前执行最后一次 RAR，作为单独调度消融。

## 7. 最终联合方法

在各单模块完成验证后，最终候选方法定义为：

```text
固定质量 RK 残差损失
+ 传播导向 G-final
+ interval-aware RAR
+ all-stage RMS 候选评分
+ 连续冻结 teacher 标签
+ 空间多样性约束
+ 固定点集 L-BFGS
```

即：

```text
L_D = L_RK + L_boundary + λ_g G_final
```

RAR 默认按 `s_rms` 选择物理一致性最差区域；Gradient 专门改善最终传播残差的局部形状。二者分工明确：

```text
RAR：决定在哪里训练
Gradient：决定在这些点上额外约束什么
```

还应测试 `RAR score=final`，用于判断让两个模块共同面向传播残差是否会产生更强协同或造成过度集中。

## 8. 软件架构重构

当前增强训练器接近千行，数学对象、采样、优化和记录混在同一文件。建议拆分为：

```text
code/common_tf/src/
  residuals/
    rk_residual.py          # r、r_x、PDE operator
  losses/
    base_loss.py            # fixed-mass / legacy SSE
    gradient_loss.py        # G-all / G-final / G-risk
  labels/
    frozen_teacher.py       # teacher 值与导数
    initial_profile.py      # 解析初值/样条初始快照
  sampling/
    candidate_pool.py       # Sobol/LHS/随机候选
    rar.py                  # score、贪心选点、阈值状态
  training/
    interval_state.py       # 当前区间状态
    trainer.py              # Adam、RAR、L-BFGS 状态机
    checkpoint.py           # 保存与恢复
  evaluation/
    metrics.py
    diagnostics.py
  provenance/
    manifest.py
```

配置采用明确枚举，拒绝含糊组合：

```yaml
loss:
  residual_reduction: fixed_mass

gradient:
  enabled: true
  target: final             # all | final
  weighting: none           # none | residual_power
  weight: 0.003
  adam: true
  lbfgs: true

rar:
  enabled: true
  score: all_rms            # all_rms | final | max
  candidate_sampler: sobol
  candidate_points: 10000
  add_points: 10
  max_points: 250
  min_distance_ratio: 0.25
  lifecycle: reset_each_interval
  stopping: fixed_budget
```

启动时进行配置校验，例如：

- `gradient.enabled=true` 时必须显式给出 target 和 weight；
- adaptive threshold 必须指定 `τ`；
- `max_points >= base_points`；
- 输出目录若已有不同 config hash，拒绝覆盖；
- 名为 RAR 的正式实验若最终新增点为 0，状态应标记为 `rar_inactive`。

## 9. 正确性测试体系

### 9.1 单元测试

1. 向量化 RK residual 与 legacy 逐 stage 实现一致。
2. Burgers、Allen-Cahn operator 与手工公式一致。
3. `r_x` 自动微分与中心有限差分在内部点一致。
4. `r_x` 正确包含 `-u_n,x`。
5. frozen teacher 在区间训练中参数不变化。
6. RAR `all_rms/final/max` score 与人工数组结果一致。
7. top-m 贪心选择同时满足与旧点、批内点的最小距离。
8. interval threshold 在新区间正确重置。
9. fixed-mass loss 在复制相同点后数值不变。
10. 指标排除给定初始帧。

### 9.2 集成测试

1. 所有增强关闭时，enhanced trainer 与统一基线一致。
2. RAR 关闭时不生成候选点或改变训练集。
3. Gradient 关闭时不计算三阶导数。
4. 一区间 smoke test 可完成训练、评估和保存。
5. 中断后恢复与连续运行结果在容差内一致。
6. RAR 新点标签只来自 frozen teacher，不访问未来参考解。
7. L-BFGS 期间点集与 teacher 固定。

### 9.3 数值回归测试

建立小网络、少点数、少迭代 golden cases，锁定：

- 初始 loss；
- 一次 Adam 后 loss；
- RAR 选点；
- 区间末预测；
- checkpoint resume。

## 10. 实验设计

### 10.1 阶段 I：SR-PINN-RK 复现

目标：证明基础实现可信。

实验：

- Burgers、Allen-Cahn；
- 与韦昌论文一致的网络、RK 阶数和优化日程；
- 记录逐时间步误差、最大相对误差、预测图和 loss 曲线；
- 验证固定 250 等配置能达到论文同数量级结果。

### 10.2 阶段 II：Gradient 基元实验

组别：

```text
A: no Gradient
G-all: 全 stage Gradient
G-final: 最终传播残差 Gradient
G-risk: G-final + 残差风险加权
```

变量：

- `λ_g` 搜索；
- Adam/L-BFGS 使用策略；
- 梯度参数范数与方向冲突；
- Burgers/Allen-Cahn/平滑方程。

输出：

- 精度—λ 曲线；
- 误差随时间曲线；
- `||r_x||` 空间分布；
- 参数梯度范数比例与余弦相似度；
- 运行时间与显存。

### 10.3 阶段 III：RAR 基元实验

必须包含随机增点对照：

```text
A200: 固定 200
Random200→250: 相同时间随机增加 50 点
RAR-rms200→250
RAR-final200→250
A250: 固定 250
```

这能区分：

```text
点数增加的收益
动态加入的收益
残差选择的收益
从一开始使用 250 点的收益
```

输出：

- 误差—新增点数；
- 误差—时间；
- 每批点坐标；
- 与真实误差高值区的重合率（仅分析，不用于训练）；
- 最小距离、覆盖熵、分区点数；
- monitor residual 的均值和最大值。

### 10.4 阶段 IV：2×2 因子主实验

统一使用同一训练器：

| 组别 | Gradient | RAR | 初始/最大点数 |
|---|---|---|---:|
| A | 否 | 否 | 200/200 |
| B | 是 | 否 | 200/200 |
| C | 否 | 是 | 200/250 |
| D | 是 | 是 | 200/250 |

附加资源对照：

```text
A250：固定 250
Random200→250：随机增点
Compute-matched A/B：给予与 RAR 搜索相同的额外训练时间
```

### 10.5 协同效应定义

不能只凭 `D<A` 声称协同。对每个 seed 和误差指标 `E`，使用对数尺度因子交互：

```text
I = log(E_D) - log(E_B) - log(E_C) + log(E_A)
```

- `I < 0`：D 优于 B、C 独立改善的乘法预期，存在正协同；
- `I ≈ 0`：效果近似独立叠加；
- `I > 0`：两模块相互干扰。

等价的直观判据是：

```text
E_D < E_B × E_C / E_A
```

同时必须检查 `E_D<E_B` 和 `E_D<E_C`。

### 10.6 阶段 V：跨 PDE 验证

建议：

1. **Burgers**：激波/陡峭梯度，主验证对象。
2. **Allen-Cahn**：多界面及自回归误差持续增长。
3. **Heat equation**：平滑负对照，验证增强方法不会无条件破坏简单问题。
4. **扩散反应方程**：若论文工作量允许，作为额外泛化实验。

前两项为论文最低完整闭环，Heat equation 用于增强论证质量。

## 11. 公平比较的三种口径

### 11.1 等训练点预算

比较最终最多 250 点下 A250、Random、C、D，回答采样位置是否有效。

### 11.2 等优化步数

Adam/L-BFGS 迭代次数相同，回答算法在相同训练日程下的结果。

### 11.3 等实际时间

给每组相同 wall-clock 预算，RAR 搜索和 Gradient 高阶导数时间全部计入，回答实际效率。

论文应同时报告三者，避免把“点少”直接解释成“成本低”。最终用误差—时间 Pareto 前沿评价综合效率。

## 12. 指标体系

### 12.1 精度

- 预测帧总体相对 L2：只计算 `prediction[1:]`；
- 每时间步相对 L2；
- 最大单步相对 L2；
- 终点相对 L2；
- 最大绝对误差；
- 高梯度区域局部相对 L2；
- 误差随时间曲线 AUC。

### 12.2 物理一致性

- 固定 monitor grid 上的 `RMS(all r_i)`；
- final residual RMS；
- residual-gradient RMS；
- 边界残差；
- 每区间训练损失与独立 monitor residual。

### 12.3 稳定性

- 多 seed 均值、标准差、中位数、IQR；
- 最坏 seed；
- 自回归误差增长率；
- NaN、优化失败和异常终止率。

### 12.4 效率

- Adam、RAR、L-BFGS、评估和总耗时；
- L-BFGS `nfev/nit`；
- 候选点评估总数；
- 训练点积分，即每步点数之和；
- 峰值内存；
- 达到指定误差阈值的时间和新增点数。

### 12.5 RAR 机制

- 新增点最小/平均间距；
- 空间覆盖熵；
- 各区域新增点数；
- 新增点 score 分布；
- score 与真实误差的相关性；
- 补点前后 monitor residual 与真实误差变化。

## 13. 随机种子与统计分析

正式主实验建议 10 个共享 seed；所有方法在同一 seed 下共享：

- 网络初始化；
- 初始训练点；
- 候选池 seed 规则；
- 调度和优化器设置。

统计报告：

- 均值 ± 标准差；
- 中位数与 IQR；
- A/B、A/C、A/D、B/D、C/D 的逐 seed 配对差值；
- bootstrap 95% 置信区间；
- 配对置换检验或 Wilcoxon signed-rank 检验；
- 对数误差上的协同交互项及置信区间。

超参数调优 seed 与正式评估 seed 分离，防止以测试结果选择配置。

## 14. 运行记录、复现与恢复

每个 run 创建不可覆盖目录：

```text
outputs/<experiment>/<timestamp>-<config_hash>/
```

保存：

```text
config.resolved.yaml
manifest.json
metrics.json
interval_metrics.jsonl
optimizer_history.jsonl
rar_events.jsonl
prediction.npy
reference.npy
teacher_interval_<n>.weights.h5
student_interval_<n>.weights.h5
checkpoint_state.json
plots/
```

`manifest.json` 至少包含：

- 完整配置 hash；
- 源码 hash/commit；
- Python、TensorFlow、NumPy、SciPy 版本；
- 操作系统和设备；
- 随机种子；
- 开始/结束时间；
- 完成、失败、中断、恢复状态；
- 各模块是否实际生效以及新增点总数。

每个 interval 结束原子保存 checkpoint。恢复时必须恢复：

- student/teacher 权重；
- Adam/L-BFGS 阶段位置；
- 当前自回归区间；
- RAR 点集、阈值状态和 RNG 状态；
- 已完成预测与指标。

## 15. 可视化与论文图表

建议最终论文至少包含：

1. SR-PINN-RK 自回归传播示意图。
2. G-all 与 G-final 数学对象对比图。
3. interval-aware RAR 流程图。
4. A/B/C/D 逐时间步误差曲线。
5. 误差—点数、误差—时间 Pareto 曲线。
6. RAR 点分布与真实误差/残差热图。
7. Gradient 前后 `r_f` 与 `∂r_f/∂x` 曲线。
8. 多 seed 箱线图或 violin plot。
9. 协同交互项及置信区间图。
10. Burgers、Allen-Cahn、Heat 的预测—参考—绝对误差对比。

## 16. 实施阶段与验收门

### Gate 1：数学正确性

- residual 与 legacy 公式一致；
- `r_x` 通过有限差分验证；
- teacher 值和导数正确；
- RAR score 和距离约束单元测试通过。

### Gate 2：基础复现

- 统一 trainer 的增强全关闭结果达到现有基线同数量级；
- Burgers 与 Allen-Cahn 基础预测符合韦昌论文趋势；
- checkpoint 连续运行与恢复运行一致。

### Gate 3：单模块成立

- Gradient 至少在一个高梯度 PDE 上跨 seed 改善，并明确 G-all/G-final 差异；
- RAR 显著优于 Random200→250，而不仅仅优于 A200；
- 所有机制图证明模块实际按设计工作。

### Gate 4：联合方法成立

- D 同时优于 B 和 C，或在误差—时间/误差—点数前沿上占优；
- 协同交互项有稳定方向；
- 若无正协同，如实结论为“RAR 主导、Gradient 贡献有限”，不强行包装。

### Gate 5：论文结论成立

- 至少 Burgers 与 Allen-Cahn 完成全部主实验；
- 10 seeds 或足以支持统计结论的重复实验；
- 精度、稳定性、效率三类证据齐全；
- 所有表格能由保存产物自动生成。

## 17. 推荐的最终论文贡献表述

在实验支持的前提下，贡献可以组织为：

1. 提出面向自回归传播输出的 RK 最终残差梯度约束，区别于对全部物理残差统一求导的标准 gPINN。
2. 提出适用于 SR-PINN-RK 的区间级连续域 RAR，通过冻结 teacher 为任意连续新增点提供一致的自回归标签。
3. 设计 all-stage residual score 与空间多样性约束，使补点同时兼顾物理一致性和空间覆盖。
4. 从等点数、等迭代和等时间三个角度系统评估 Gradient、RAR 及其交互作用。

如果最终数据不支持第 1 或第 4 点，应收缩表述，不能预先把预期效果写成既定贡献。

## 18. 对现有数据的处理

现有固定 200、固定 250、B、C 和未完成 D 全部保留，标记为：

```text
pilot / exploratory experiments
```

它们可用于：

- 发现 seed 敏感性；
- 确定 RAR 可能有效；
- 定位采点扎堆和阈值问题；
- 估算正式实验运行资源。

由于方法定义、配置和记录体系将发生变化，现有数据不与重构后的正式结果混入同一统计表。

## 19. 建议的实施顺序

1. 冻结并归档当前代码与 pilot 数据。
2. 建立统一 residual/loss/teacher/RAR 接口和完整测试。
3. 实现 resolved config、manifest、JSONL 日志和 interval checkpoint。
4. 用增强全关闭模式复现 A200/A250。
5. 完成 G-all、G-final 及权重实验。
6. 完成 Random/RAR-rms/RAR-final 采样实验。
7. 固定 Gradient 与 RAR 单模块配置。
8. 运行 A/B/C/D 2×2 因子实验。
9. 运行等时间和等点数对照。
10. 扩展 Allen-Cahn 与 Heat equation。
11. 完成多 seed 统计、机制图和论文表格。
12. 根据真实结果确定最终贡献表述，而不是反向选择数据。

## 20. 待补充资料 / 待验证引用

1. gPINN 正式期刊版本信息及最终引用格式需要按学校规范核对。
2. 韦昌论文训练点数和作者原始代码若可获得，应进一步核对严格复现条件。
3. 当前项目缺少可识别 Git 历史；正式实验前应建立版本控制或至少生成源码归档 hash。
4. Heat equation 与扩散反应方程的正式参考数据、边界条件和评估时间网格尚需确定。
5. 学校对重复实验数量、统计检验和论文图表格式的具体要求尚未提供。
