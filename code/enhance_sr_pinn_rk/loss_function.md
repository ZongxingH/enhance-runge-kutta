# 固定 250 点正式实验的损失与 RAR 定义

本文档描述当前正式 B250/C250/D250 配置实际使用的方法，不描述历史归档实验。

## 1. SR-PINN-RK 基础损失

对第 `n` 个自回归时间区间，网络同时输出 `q` 个隐式 Runge-Kutta stage 和终点输出。统一记为 `U_i(x)`，其离散残差为：

```text
r_i(x) = U_i(x) + Δt Σ_j a_ij N[U_j](x) - u_n(x),  i=1,...,q+1
```

其中最后一行使用 RK 权重 `b_j`，对应将传给下一时间区间的终点输出。基础损失与固定 250 点基线一致：

```text
L_RK = Σ_x Σ_i r_i(x)^2
L_base = L_RK + L_boundary
```

Burgers 使用两端 Dirichlet 边界损失。正式配置保持 `q=50`、初始训练点数 250、网络结构、seed、Adam 步数和 L-BFGS-B 预算不变。

## 2. G-final 梯度增强

正式 Gradient 只约束最终传播残差：

```text
r_f(x) = r_{q+1}(x)
∂x r_f(x) = ∂x estimate_f(x) - ∂x u_n(x)
L_G = mean_x[(∂x r_f(x))²]
L_Adam = L_base + λ_G L_G
λ_G = 0.001
```

`∂x u_n` 不能遗漏。初始区间使用参考初值的三次样条及其解析一阶导数；后续区间使用冻结的上一时间区间网络（teacher）同时生成 `u_n(x)` 和 `∂x u_n(x)`。teacher 在当前区间内不更新，因此 RAR 新增的连续坐标也有一致标签。

代码保留三阶自动微分实现作为小规模正确性 oracle。但 `q=50` 下，对 Gradient 损失求参数梯度会形成高阶大图，实测不适合当前机器。因此正式 B250/D250 使用中心有限差分：

```text
∂x r_f(x) ≈ [r_f(x+ε)-r_f(x-ε)]/(2ε),  ε=10^-3
u_n(x±ε) ≈ u_n(x) ± ε ∂x u_n(x)
```

有限差分 Gradient 按 25 点 microbatch 计算。每个 microbatch 按点数比例累加参数梯度，完整 250 点只执行一次 Adam 更新，所以它不改变训练步数或有效损失权重。Gradient 不进入 L-BFGS-B；这样避免 L-BFGS 每次函数求值构建高成本图，并保持其目标在一个阶段内固定。

## 3. 恒预算 RAR-Replace

每个时间区间都从与 A250 相同的初始 250 点开始。Adam 第 500 和 1000 步分别进行一次替换，每次最多 10 点：

```text
250 active points - 10 low-value points + 10 selected points = 250 points
```

候选池为区间内均匀随机生成的 5000 个连续坐标。候选残差按 128 点分块计算，默认分数为全部 RK 残差的 RMS：

```text
score(x) = sqrt(mean_i r_i(x)^2)
```

选择按分数从高到低进行。候选与旧点之间使用 `min_distance=1e-4` 防数值重复；同一批新点之间使用 `selection_min_distance=1e-2` 防止全部挤入极窄区域。删除按 active 点残差从低到高进行。左右边界保留，并限制替换后相邻点的最大空洞。若约束下无法完成全部替换，本次 RAR 放弃，不允许为了凑数加入近重复点或破坏覆盖约束。进入 L-BFGS-B 后不再改变点集。

R250 使用与 C250 相同的候选生成 seed、候选规模、触发次数、替换数量、间距和覆盖约束，但候选选择与 active 点删除均为随机。随机组不计算无用的候选/active 残差，从而避免额外显存或统一内存占用；其 wall-clock 单独报告，不把省去 RAR 打分的时间伪装成精度改进。

## 4. D250 联合方法

D250 的目标函数和点集更新为：

```text
Adam:    L_base + 0.001 L_G，且在规定 step 执行 RAR-Replace
L-BFGS:  L_base，点集冻结
```

D250 的 Gradient 配置必须逐字段等于 B250，RAR 配置必须逐字段等于 C250。只有 D 在误差上同时优于 B、C，并且

```text
I = log(E_D) - log(E_B) - log(E_C) + log(E_A) < 0
```

在共享 seed 上稳定成立，才能称为联合协同；否则只能报告独立改善或无协同。

## 5. 资源与恢复语义

- Gradient microbatch 为 25；RAR candidate/active chunk 为 128。
- 每 100 个 Adam step 保存模型、teacher、Adam 状态、点集、预测、RAR RNG 和事件。
- 历史按 JSONL 流式写入，不在内存中保存完整列表。
- 达到内存软阈值时先保存再退出；重新执行同一命令恢复。
- SciPy L-BFGS-B 曲率历史不能序列化，中断后只可由当前权重重启，并明确标记，不纳入正式统计。
