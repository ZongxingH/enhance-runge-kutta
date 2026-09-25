# 基于固定 250 点复现基线的 Gradient–RAR 实施方案

> ⚠️ **本方案的实验结论已被推翻，仅作历史记录。** （标记于 2026-09-19）
>
> **2026-09-23 追加**：第 8 节的组别表（C270 / C300 等）仅为本方案的历史设计，
> **不是当前策略**。现行 RAR 策略见
> `docs/02-实验方案/2026-09-23-已跑实验与待跑实验.md` 与
> `code/enhance_sr_pinn_rk/loss_function.md` 第 3.3 节：
> **Replace 模式 + 触发点第 300、600 步（15 / 10 点），恒 250 点**，
> 即 `configs/burgers_q50_seed42_n250_unified_c250_300_600.yaml`。
> （当天早些时候曾决定"只把 `replace` 换成 `add`、`max_points: 280`"，**已作废**：
> 换点后损失跳升的主因是剩余 Adam 步数不够，把触发点前移后 Replace 模式即可超过基线。）
>
> 已失效的结论：
> - 第 5 节称"只有固定 250 点配置能够稳定复现韦昌论文同数量级结果"——实测 n250 与 n200 的差异非单调且强烈依赖 seed，该判断不成立；
> - Gate A 以"最大单步误差低于 0.009"作为复现验收门槛——该门槛过宽，且未考虑种子方差，不能作为复现判据；
> - 全文的 A/B/C/D 对比设计基于单 seed，结论不可用。
>
> 仍然有效的内容：配置继承关系、采样实现（`RandomState(seed).choice` 无放回抽取）等技术细节。
>
> 替代文档：`docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md`

## 1. 前提与总体决策

目前只有固定 250 点配置能够稳定复现韦昌论文同数量级结果，因此正式研究以固定 250 点 SR-PINN-RK 为唯一母基线，不再以固定 200 点作为方法开发起点。

需要锁定的基线参数为：

| 类别 | 参数 |
|---|---|
| PDE | 一维黏性 Burgers 方程 |
| 空间域 | `[-1, 1]` |
| 起始时间 | `t=0.1` |
| 时间步长 | `Δt=0.1` |
| 自回归区间 | 8 个，预测至 `t=0.9` |
| 初始训练点 | 250 个 |
| RK 阶数 | 50 |
| 网络输出 | 51 |
| 隐藏层 | 3 层，每层 50 个神经元 |
| 激活函数 | `tanh` |
| 输出偏置 | 关闭 |
| 数值类型 | `float32` |
| 初始区间 | Adam 1000 + L-BFGS 1700 |
| 后续区间 | Adam 1000 + L-BFGS 350 |
| Adam 学习率 | 0.001 |

现有 seed=42 结果为：

```text
全时域相对 L2：      0.0032517
最大单步相对 L2：    0.0047716
最大绝对误差：        0.0139403
```

它已经满足韦昌论文 Burgers 最大相对误差低于约 0.009 的数量级要求，应作为回归基准长期冻结。

## 2. 基于 n250 后研究问题的调整

固定 250 已覆盖参考网格 256 点中的绝大多数点，因此研究重点不能再表述为“通过 RAR 弥补严重欠采样”。更准确的问题应是：

1. 在一个已经能够高精度求解的 SR-PINN-RK 基线上，Gradient 能否进一步降低传播误差或最坏时间步误差？
2. 在总点数保持 250 不变时，用高残差连续点替换低价值点，能否优于固定 250？
3. 在允许增加少量点时，RAR 是否优于相同数量的随机增点和固定连续点？
4. Gradient 与 RAR 是否在误差、稳定性或达到目标精度的速度上形成协同？

由此将 RAR 分成两条正式路线：

- **RAR-Replace**：250 点预算不变，作为主创新路线；
- **RAR-Add**：250 增至 260/270/300，作为对原始 RAR 加点策略的补充研究。

## 3. 基线冻结与统一训练器

### 3.1 建立不可变基线配置

新增正式配置：

```text
configs/formal/burgers_q50_n250_baseline.yaml
```

该配置复制当前已复现参数，随后不再原地修改。每次运行自动复制为：

```text
outputs/<run_id>/config.resolved.yaml
```

### 3.2 在增强训练器中重跑 A250

固定 250 当前使用基础训练器，而 B/C/D 使用增强训练器。正式消融必须由同一训练器执行：

```yaml
gradient:
  enabled: false
rar:
  enabled: false
```

定义两个基线：

- `A250-paper`：当前已经复现的原始训练器结果；
- `A250-unified`：增强统一训练器关闭所有模块后的结果。

验收条件：

1. 初始 250 个训练索引完全一致；
2. 网络初始权重完全一致；
3. 初始 loss 在设定浮点容差内一致；
4. `A250-unified` 最大单步相对 L2 仍低于 0.009；
5. 多 seed 误差分布与 `A250-paper` 没有系统性偏移。

后续所有 B/C/D 与 `A250-unified` 比较。

## 4. 连续自回归标签：冻结 Teacher

固定 250 的基础训练只在固定网格点上传播标签，因此当前实现可以工作。但 RAR-Replace 和 RAR-Add 会加入参考网格之外的连续点，必须为任意 `x` 提供一致的上一时刻标签。

每个区间结束时：

```text
student_n：保留权重，作为下一段训练初值
teacher_n：复制并冻结当前权重，定义下一段标签函数
```

下一段任意连续点使用：

```text
u_n(x)   = teacher_n.final_output(x)
u_n,x(x) = ∂ teacher_n.final_output(x)/∂x
```

teacher 输出必须 `stop_gradient`，不能随 student 更新。

这样可保证：

- A250 在原固定点上的标签与当前基线一致；
- RAR 连续新点不再依赖 256 点线性插值；
- Gradient 能正确计算残差梯度中的 `-u_n,x`；
- 不使用未来精确解。

初始 `t=0.1` 快照建立冻结三次样条标签函数，同时提供值与一阶导数。该样条只表示已给定初始标签，不包含未来时间信息。

## 5. n250 下的 Gradient 方案

### 5.1 基础残差

保持韦昌 SSE 主损失：

```text
r_i(x) = U_i(x) + Δt Σ_j A*_{ij} N[U_j](x) - u_n(x)
L_RK = Σ_x Σ_i r_i(x)²
L_A = L_RK + L_b
```

主实验点数始终为 250，因此不需要为 Gradient 主实验改变韦昌损失尺度。

### 5.2 G-all：标准参照

```text
G_all = L_x² × mean_{x,i}[(∂r_i/∂x)²]
L_B-all = L_A + λ_g G_all
```

这是最接近原始 gPINN 的离散 RK 迁移，用于回答标准梯度增强是否有效。

### 5.3 G-final：论文主候选

```text
G_final = L_x² × mean_x[(∂r_f/∂x)²]
L_B-final = L_A + λ_g G_final
```

`r_f` 对应会传播到下一时间区间的最终输出，因此它与课题的“降低自回归误差传播”目标最直接对应。

### 5.4 正确的残差梯度

必须计算：

```text
∂r_i/∂x = U_i,x + Δt Σ_j A*_{ij} ∂N[U_j]/∂x - u_n,x
```

不能省略 teacher 标签导数，也不建议继续将有限差分作为正式默认。正式实现使用自动微分，有限差分只用于单元测试验证。

### 5.5 Gradient 实验顺序

第一层：

```text
A250
B250-G-all
B250-G-final
```

第二层：对胜出的 Gradient target 比较：

```text
无加权
残差幅值加权
当前 bounded-relative 权重
```

第三层：比较优化阶段：

```text
Adam 与 L-BFGS 全程启用
仅 Adam 启用
仅初始区间 L-BFGS 启用
```

每层只改变一个因素，不能继续使用当前五种策略捆绑的 B。

### 5.6 Gradient 权重

建议完整搜索：

```text
λ_g ∈ {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3,
       1e-2, 3e-2, 1e-1}
```

n250 基线误差已经很低，Gradient 权重的搜索范围应比当前单独使用 `0.01` 更完整。调参 seed 与正式评估 seed 分开。

同时记录：

```text
||∇θL_A||
||∇θ(λ_gG)||
cos(∇θL_A, ∇θG)
```

判断 Gradient 与基础物理目标是协同还是冲突。

## 6. 主路线：RAR-Replace，始终保持 250 点

### 6.1 研究意义

RAR 原论文采用增点，但固定 250 已几乎覆盖参考网格。若继续单纯增点，改进可能只是数据量增加。RAR-Replace 保持总数恒定，可以直接验证“自适应点分布”本身是否优于韦昌固定点分布。

### 6.2 每次替换流程

在 Adam warm-up 后：

```text
1. 在连续域候选池计算 RAR score；
2. 贪心选择 m 个高 score 且相互分离的新点；
3. 在当前 250 点中选择 m 个低效点；
4. 在不破坏边界锚点和全域覆盖的条件下执行替换；
5. 总训练点数仍为 250；
6. 继续 Adam；
7. L-BFGS 前冻结点集。
```

### 6.3 新点评分

默认使用全部 RK 残差 RMS：

```text
s_add(x) = sqrt(mean_i(r_i(x)²))
```

补充比较：

```text
s_add_final(x) = |r_f(x)|
s_add_max(x)   = max_i |r_i(x)|
```

不再使用当前的第 1 stage 残差。

### 6.4 删除点效用

不能简单删除残差最小点，否则会在平滑区域形成大空洞。为每个现有内部点定义：

```text
utility(x_k) = normalized_residual_score(x_k)
             + μ × coverage_importance(x_k)
```

其中 coverage importance 可以由删除该点后相邻间距增量定义。删除点必须同时满足：

- 不是左右边界锚点；
- 删除后最大空间间隔不超过规定上限；
- 当前批次删除不会破坏每个空间分箱的最低点数；
- 优先删除低残差且局部冗余的点。

### 6.5 空间约束

新增点采用贪心多样性选择，同时约束：

```text
distance(new, existing_kept) >= d_min
distance(new_i, new_j)       >= d_min
```

参数：

```text
d_min = β × median_spacing(S_250)
β ∈ {0.1, 0.25, 0.5}
```

并设置覆盖约束：

```text
max_gap <= γ × baseline_max_gap
γ ∈ {1.0, 1.25, 1.5}
```

### 6.6 Replace 调度

建议先测试：

```text
warm-up = 200 Adam steps
每 200 steps 替换一次
m ∈ {2, 5, 10}
每区间最多替换总数 ∈ {10, 20, 50}
```

注意“累计替换 50 次”不等于最终 50 个点都改变，因为后续可再次移动早期自适应点。必须记录点的生命周期。

### 6.7 区间策略

比较：

- 每个区间恢复原始固定 250 点；
- 从上一区间自适应 250 点继续；

Burgers 激波位置相对稳定，跨区间保留可能有效；Allen-Cahn 界面变化时重新自适应可能更好。正式结论由实验决定。

## 7. 补充路线：RAR-Add，250 增至更大点数

### 7.1 点数预算

完整测试三个预算：

```text
250 → 260
250 → 270
250 → 300
```

每次增加 10 点，候选点由 frozen teacher 提供标签。

### 7.2 保持残差块权重一致

RAR-Add 改变点数后，直接 SSE 会放大残差块权重。建议定义：

```text
L_RK_add = (250 / N_current) × Σ_{x∈S_current,i} r_i(x)²
```

这样当 `N_current=250` 时与韦昌基线完全相同，增点后总残差权重保持在 250 点尺度。另跑一个 legacy SSE 对照，用于判断收益是否来自权重增长。

### 7.3 必须配置的对照

每个最大点数都需要：

```text
Random-Add：在相同训练步加入相同数量随机连续点
RAR-Add：加入高残差连续点
Fixed-Continuous：从区间开始就使用相同数量固定连续点
```

例如对 270 点：

```text
A250
Random250→270
RAR250→270
Fixed270-continuous
```

只有 RAR 显著优于 Random-Add，才能说明残差选择有效；只有优于 Fixed270，才能说明动态加入本身有价值。

## 8. n250 正式实验矩阵

### 8.1 250 点恒定预算主实验

| 组别 | Gradient | 采样 | 点数 |
|---|---|---|---:|
| A250 | 无 | 固定 | 250 |
| B250 | G-final | 固定 | 250 |
| R250 | 无 | Random-Replace | 250 |
| C250 | 无 | RAR-Replace | 250 |
| BR250 | G-final | Random-Replace | 250 |
| D250 | G-final | RAR-Replace | 250 |

这是论文最重要的主表，因为所有方法始终使用 250 点，且 A250 直接继承已经复现成功的韦昌参数。

### 8.2 增点补充实验

| 组别 | Gradient | 采样 | 点数 |
|---|---|---|---:|
| A250 | 无 | 固定 | 250 |
| B250 | G-final | 固定 | 250 |
| C270 | 无 | RAR-Add | 250→270 |
| D270 | G-final | RAR-Add | 250→270 |
| Random270 | 无/有 | Random-Add | 250→270 |
| Fixed270 | 无/有 | 固定连续点 | 270 |
| C300/D300 | 对应设置 | RAR-Add | 250→300 |

### 8.3 Gradient 参照实验

必须额外保留：

```text
B250-G-all
B250-G-final
```

否则无法说明 final-residual Gradient 相比标准迁移的必要性。

## 9. 协同效应判定

恒定 250 点主实验中，以误差 `E` 为例：

```text
I = log(E_D250) - log(E_B250) - log(E_C250) + log(E_A250)
```

判断：

- `I<0`：联合方法优于两个模块独立改善的乘法预期；
- `I≈0`：近似独立叠加；
- `I>0`：存在干扰。

同时要求：

```text
E_D250 < E_B250
E_D250 < E_C250
```

如果最终误差相近，还可以使用：

- 最大单步误差；
- 终点误差；
- 误差曲线 AUC；
- 达到误差阈值所需时间；
- 最坏 seed；

判断是否存在稳定性或效率协同。

## 10. n250 下的评价重点

固定 250 已达到约 `3e-3` 的总体误差，进一步改善可能不会在单一总体指标上非常大。必须同时关注：

1. 最大单步相对 L2；
2. `t=0.9` 终点误差；
3. `t=0.2~0.4` 激波形成阶段误差；
4. `x≈0` 附近局部误差；
5. 最大绝对误差；
6. 误差曲线 AUC；
7. 多 seed 最坏值和方差；
8. 固定 monitor pool 上的 RK residual 与 residual gradient；
9. 实际总时间、RAR 时间和 L-BFGS nfev。

总体相对 L2 应排除直接复制的 `t=0.1` 初始帧：

```text
E_global = ||prediction[1:] - reference[1:]||₂ / ||reference[1:]||₂
```

## 11. 随机种子设计

固定 250 虽然初始点随机性较弱，但网络优化仍可能存在 seed 波动。建议：

- 参数探索：3 个调参 seed；
- 正式 Burgers 主实验：10 个共享 seed；
- Allen-Cahn 验证：至少 5 个共享 seed，理想为 10 个；
- 所有 A/B/C/D 在同一 seed 下共享网络初始化和初始 250 点；
- RAR/Random 使用独立但可推导的采样 seed。

所有 seed 和所有实验组必须串行执行。先完成单 seed 冒烟与峰值内存标定，再逐步扩大到 3 seed 和正式 seed；禁止一次启动多个 TensorFlow 训练进程。

报告均值、标准差、中位数、IQR、逐 seed 配对差值、bootstrap 95% 置信区间和协同交互项。

## 12. 资源约束与 OOM 防护

### 12.1 风险来源

固定 250 个训练点本身不是主要风险。当前实现中更容易造成内存峰值的路径是：

1. RAR 将 5000 个连续候选点一次送入包含 51 个 RK 输出和二阶空间导数的残差计算；
2. `G-all` 自动微分需要构造 51 个残差分量的空间梯度，Burgers 算子最高涉及 `u_xxx`；
3. Gradient 若直接用于整批 L-BFGS，每次目标函数及参数梯度计算都会构造高阶导数图；
4. 当前 SciPy L-BFGS-B 把 `maxcor` 固定为 50，校正历史会持续占用内存；
5. 当前 callback 每轮会重新计算 objective 和完整 progress metrics；
6. 当前训练历史始终保存在 Python 列表中，且没有 Adam 中途、阶段边界和区间边界的完整恢复点；
7. 若多个 seed 或多个 A/B/C/D 组并行运行，会叠加 TensorFlow 运行时、模型和自动微分图的常驻内存。

因此资源策略的原则是：**不改变固定 250 的科学设置，只改变计算的组织方式和实验调度方式。**

### 12.2 单任务串行调度

- 任意时刻只允许一个训练进程；
- 每个“方法 × seed”使用独立子进程，运行完成后退出进程，确保 TensorFlow 缓存由操作系统回收；
- 不在同一 Python 进程中循环训练多个配置；
- 统计汇总、绘图和训练不并发；
- 调度器使用清单状态 `pending/running/completed/failed/oom_guarded`，已完成项不重复运行；
- 每次只提交下一项，先 A250，再 B250、C250、D250，避免同时占用资源。

### 12.3 RAR 候选池分块

保留逻辑候选池规模 5000，但不得一次构造 5000 点的 TensorFlow 导数图。建议：

```text
生成固定的 5000 个 candidate_x
    -> 按 64/128/256 点分块计算 residual score
    -> 在 CPU 侧流式累计 sum、count、max 和 top-k
    -> 拼接的仅是脱离计算图的 x 与标量 score
    -> 完成全池扫描后执行多样性选择
```

默认从 `candidate_chunk_size=128` 开始标定。若峰值资源仍高则降至 64；只有峰值内存连续安全时才尝试 256。分块前固定候选数组和顺序，因此候选集合、均值阈值和 top-k 结果不因分块改变。每块结果必须立即 `.numpy()`/`stop_gradient`，释放临时张量，不保留 TensorFlow 张量列表。

RAR-Replace 的删除点评分也以 250 点分块或整批完成，不与 5000 点候选图同时驻留。5000 是搜索预算，不是训练批量。

### 12.4 Gradient 微批与阶段策略

Adam 中将 250 点划分为 `gradient_microbatch_size=25/50` 的确定性微批，逐批计算 Gradient 参数梯度并累加，最后只执行一次优化器更新。实现时必须保持：

- 各微批 SSE 相加，而不是对微批均值再次平均；
- 边界损失每个优化步只计算一次；
- Gradient 权重与完整 250 点计算严格同尺度；
- 微批顺序固定，不改变实验 seed；
- 基础残差和 Gradient 可以分别分块，但合成的参数梯度等价于完整批次目标。

`G-final` 是主实验候选，也天然比 `G-all` 占用更少内存；但不能因为资源有限就删除 `G-all`。`G-all` 作为标准参照可使用点微批和 RK 输出列分块完成。先用很小样例验证分块结果与整批结果的一致性，再用于正式实验。

### 12.5 L-BFGS 的内存策略

固定 250 基线的 Adam/L-BFGS 轮数、容差和阶段顺序保持不变。内存控制采用：

1. 为 SciPy `maxcor` 增加显式配置，不再硬编码 50；
2. 先在 A250-unified 上比较 `maxcor=50/20/10` 的峰值内存与复现误差；
3. 若 20 能通过 Gate A，则所有正式 A/B/C/D 统一使用 20；否则保留 50，不能只给增强组降低；
4. L-BFGS 的损失和梯度使用确定性微批累加，点集在整个 L-BFGS 阶段保持冻结；
5. callback 只在 `log_every` 或检查点时计算诊断指标，不再每轮重复完整 objective 与高阶指标；
6. Gradient 是否进入 L-BFGS 仍作为方法消融，不把“关闭 Gradient”伪装成内存优化。

SciPy 曲率历史无法被当前实现完整序列化。若 L-BFGS 因资源保护被中止，保存当前模型权重后只能以新的曲率历史重启，并在 metadata 中标记 `lbfgs_restarted=true`。正式可比实验应避免此情况；发生后该次运行默认不进入主统计，除非全部对照组采用相同重启规则。

### 12.6 检查点与低内存日志

- 每 100 个 Adam step 原子保存轻量检查点；
- Adam 结束、L-BFGS 开始前、L-BFGS 结束和每个自回归区间结束保存完整检查点；
- 检查点包含模型、优化器、interval、step、当前 250 点、teacher 状态、RAR 状态和所有 RNG 状态；
- 训练记录改为逐行追加 JSONL，不在内存中保存完整 history 列表；
- 汇总 JSON 在训练结束后从 JSONL 流式生成；
- 每个区间结束释放临时 batch、候选张量和 tape，并执行 Python 垃圾回收；
- 不保存候选残差全张量，只保存被选点、摘要统计和必要的复现实验信息。

### 12.7 内存守卫与降级顺序

启动正式实验前先通过单区间 profiling 得到进程峰值 RSS/统一内存占用。运行器提供 `memory_soft_limit_mb`，达到软阈值时在最近安全点保存检查点并正常退出，不等待系统 OOM kill。

资源不足时只按以下顺序降峰值：

1. RAR candidate chunk：128 → 64 → 32；
2. Gradient point microbatch：50 → 25 → 10；
3. G-all 的 RK 输出列块继续缩小；
4. 在所有对照组一致且 Gate A 通过的前提下，L-BFGS `maxcor`：50 → 20 → 10；
5. 暂缓后续 seed，等待当前运行完成并释放进程。

不得以减少 250 个训练点、降低 q=50、减少网络层宽、缩短正式训练轮数或只修改某一个实验组来规避 OOM，因为这些操作会破坏与韦昌基线及 A/B/C/D 之间的可比性。

### 12.8 资源友好的实验扩展顺序

```text
单元测试（极小张量）
  -> A250 单区间峰值标定
  -> A250 完整 8 区间
  -> B/C/D 各 1 seed 串行可行性验证
  -> 3 seed 调参与机制筛选
  -> 锁定唯一配置
  -> 正式 seed 串行补齐
  -> 最后才运行 RAR-Add 和跨 PDE 扩展
```

如果 3 seed 已清楚表明某候选设置失效，则停止该分支，不继续消耗资源；但停止规则必须预先写入实验清单，避免按结果任意删实验。

## 13. 实现模块

建议建立：

```text
residuals/rk_residual.py
  residual_stack()
  residual_x_stack()

labels/frozen_teacher.py
  value(x)
  derivative(x)

sampling/rar_score.py
  all_rms()
  final()
  max_stage()

sampling/diverse_select.py
  greedy_add()
  constrained_remove()

sampling/strategies.py
  FixedSampler
  RandomReplaceSampler
  RARReplaceSampler
  RandomAddSampler
  RARAddSampler

training/interval_trainer.py
training/checkpoint.py
training/memory_guard.py
training/experiment_queue.py
evaluation/diagnostics.py
provenance/manifest.py
```

RAR-Replace 与 RAR-Add 必须共享相同 score 和候选池实现，避免两条路线产生额外代码差异。

## 14. 测试与验收

### 14.1 基线保护测试

- 增强关闭时训练点始终为原 250 点；
- teacher 在固定点产生的标签与原 `current_train` 一致；
- 初始 loss 与当前基线一致；
- 一区间与八区间回归误差不发生系统性退化。

### 14.2 Gradient 测试

- 自动微分 `r_x` 与中心有限差分一致；
- 显式包含 `-u_n,x`；
- G-all/G-final 选择列正确；
- Gradient 关闭时不构造三阶导数；
- Adam 与 L-BFGS 实际使用的 Gradient 状态写入日志。
- Gradient 微批与整批的 loss、参数梯度在数值容差内一致；
- G-all 输出列分块与未分块的小样例结果一致。

### 14.3 RAR 测试

- all-stage RMS score 计算正确；
- 不再调用 stage 0 单列评分；
- 同批新点和保留点均满足最小距离；
- Replace 后点数严格为 250；
- 边界锚点不被删除；
- 删除后最大间隔满足覆盖约束；
- interval threshold 状态不跨区间污染；
- RAR 新点标签只来自 frozen teacher。
- RAR 分块和整批候选评分、均值、最大值及 top-k 在容差内一致；
- candidate chunk 改变时，固定候选池的最终选择不变。

### 14.4 恢复与复现

- 每个 interval 结束保存 student、teacher、点集、RNG 和指标；
- 中断恢复结果与连续运行在数值容差内一致；
- 输出目录保存完整配置和源码 hash；
- 旧配置结果禁止被同名新运行覆盖。
- 内存守卫退出后可从最近 Adam/区间检查点恢复；
- 每个独立实验进程退出后资源占用回落；
- 测试调度器不会并发启动两个训练任务。

## 15. 实施顺序

1. 冻结当前固定 250 配置、权重、预测和指标作为 `A250-paper`。
2. 实现单任务实验队列、JSONL 日志、检查点和内存守卫。
3. 实现候选分块、Gradient 微批与 L-BFGS `maxcor` 配置，并完成等价性测试。
4. 建立统一训练器的 `A250-unified`，完成单区间内存标定并通过复现门。
5. 实现 frozen teacher，并验证 A250 固定点标签不变。
6. 重构 RK residual 和 `r_x`，完成解析导数测试。
7. 串行运行 G-all/G-final 权重和优化阶段实验，确定 B250。
8. 实现 Random-Replace 与 RAR-Replace，完成覆盖约束测试。
9. 串行运行 A250/R250/C250，证明 RAR 选择优于随机替换。
10. 串行运行恒定 250 点的 A/B/C/D 主实验。
11. 实现 RAR-Add 和 fixed-mass SSE，完成 260/270/300 预算曲线。
12. 运行 Random-Add、Fixed-Continuous 对照。
13. 完成等点数、等迭代、等时间三种比较。
14. 在 Allen-Cahn 上复现固定基线后重复主实验。
15. 增加 Heat equation 平滑负对照。
16. 完成多 seed 统计、机制图、协同分析和论文表格。

## 16. 阶段验收门

### Gate 0：资源安全

单区间压力测试中没有 OOM，分块/微批与整批结果一致；完整 A250 运行具备可用检查点，峰值内存低于预设软上限并留有系统安全余量。未通过 Gate 0 时不得启动多 seed 实验。

### Gate A：复现不被破坏

`A250-unified` 保持韦昌论文同数量级精度，最大单步误差低于 0.009。

### Gate B：Gradient 定义成立

G-all 和 G-final 数学实现通过导数测试；至少一个版本在多 seed 下改善某个预先指定的主指标，且没有明显破坏其他指标。

### Gate C：RAR 分布有效

RAR-Replace 显著优于 Random-Replace，且点分布没有近重复和大范围覆盖空洞。

### Gate D：联合效果可解释

D250 与 B250/C250 比较，给出交互项及置信区间。若没有正协同，论文如实报告模块作用边界。

### Gate E：效率结论成立

只有在完整计入 Gradient、候选搜索和 L-BFGS 成本后，联合方法仍在误差—时间或误差—点数 Pareto 前沿上占优，才写“效率提高”。

## 17. 对现有 n250 增强实验的定位

现有数据：

```text
A250 固定基线：              0.0032517
B250 当前 Gradient-only：    0.0032938
Gradient+RAR-adam：          0.0032341，但 RAR 实际新增 0 点
Gradient+RAR-light：         0.0033961
Gradient+RAR 旧配置：         0.0038636
```

这些结果表明：

- 当前 Gradient 没有稳定优于 A250；
- `gradient_rar_adam` 不能作为 RAR 证据；
- 旧 RAR 配置可能使结果退化；
- n250 基线已很强，需要更严格的 target、权重和机制验证。

它们全部归档为 pilot，不进入新方案正式统计。

## 18. 论文主线建议

以 n250 为基础后，论文可以形成更稳健的叙事：

1. 首先复现高精度 SR-PINN-RK，避免在未复现基线上讨论增强。
2. 分析固定 250 在自回归传播和局部激波区域仍存在的残差/误差结构。
3. 提出传播导向 Gradient，约束最终 RK 残差的空间变化。
4. 提出预算保持型 RAR-Replace，在不增加训练点数的情况下调整点分布。
5. 再以 RAR-Add 研究增加少量点时的精度—资源关系。
6. 通过 2×2 因子实验分析 Gradient 与 RAR 的独立作用和交互作用。

这条路线不会否定韦昌的固定 250，而是把它作为可靠起点，研究在高精度基线上的进一步改进及其适用边界。

## 19. 待补充资料 / 待验证引用

1. 固定 250 是否在更多 seed 下都能保持最大误差低于 0.009，需要补充重复实验。
2. 韦昌论文原始训练点选择方式和作者代码若可获得，应进一步核对。
3. RAR-Replace 属于本课题针对近饱和参考网格提出的新适配策略，不能表述为 Yu 等人原论文已有方法。
4. Allen-Cahn 的固定点数复现参数尚需先确定，之后才能迁移相同主实验。
