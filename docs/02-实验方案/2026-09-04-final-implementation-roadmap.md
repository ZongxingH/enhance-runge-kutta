# Gradient–RAR SR-PINN-RK 后续实施路线

> ⚠️ **本路线图的部分结论已被推翻，仅作历史记录。** （标记于 2026-09-19）
>
> 已失效的结论：
> - 第 5 节把"训练点数量"以外的因素排查后即认为可进入主实验；后续证明**随机种子才是主导方差来源**；
> - 第 5 节所称"Gradient 与 RAR 的独立贡献"基于单 seed（seed 42）比较，现已知该量级的差异无法与种子噪声区分；
> - 第 8 节"当前剩余工作是运行正式 B/R/C/D"已执行完毕，但结果因单 seed 而**不能作为定论**。
>
> 仍然有效的内容：Phase 0–4 的工程实现要求（资源安全层、teacher 机制、恒预算换点约束等）。
>
> 替代文档：`2026-09-19-next-experiment-plan-revised.md`

## 1. 目标定义

本课题的可验证目标不是让某一次实验的总体 L2 偶然变小，而是：

1. 在韦昌 SR-PINN-RK 固定 250 点配置上无损复现基线；
2. 通过 Gradient 降低 RK 残差的局部变化和自回归传播误差；
3. 通过 RAR 将有限的 250 点预算重新分配到高风险区域；
4. 证明 Gradient、RAR 的独立贡献和联合效应；
5. 在有限机器资源下，实验可串行、可恢复、可复现。

韦昌论文提供时间离散、自回归和 RK 残差框架；Gradient-enhanced PINN 论文提供残差梯度约束与 RAR 的参照定义；`docs/08-参考资料/open-原始开题报告.md` 提供本课题的 Burgers、Allen-Cahn、平滑方程、精度和效率目标。当前实现使用 TensorFlow，因此 `docs/08-参考资料/open-原始开题报告.md` 中的 PyTorch 描述应在论文实现章节改为 TensorFlow/Keras。

## 2. 总体原则

- 固定 250 点是唯一正式母基线；固定 200 只作历史诊断。
- `code/sr_pinn_rk` 下已复现的固定 250 baseline 只读保留；增强目录不再复制或重跑 A250。
- B/C/D 与 A250 使用同一数据、初始点选择、网络、优化阶段、训练预算和 seed；只改变表中对应的增强因素。
- 主实验采用恒预算 `RAR-Replace`；`RAR-Add` 只作为补充的资源—精度曲线。
- 先实现正确性和可恢复性，再追求更大候选池或更多 seed。
- 任何“优化”都不能单独改变某一对照组的点数、q、网络宽度或训练轮数。

## 3. 目标实验定义

### 3.1 恒预算主矩阵

| 组别 | Gradient | 采样策略 | 总点数 |
|---|---|---|---:|
| A250 | 无 | 固定 250 | 250 |
| B250 | G-final（另报 G-all） | 固定 | 250 |
| R250 | 无 | Random-Replace | 250 |
| C250 | 无 | RAR-Replace | 250 |
| D250 | G-final | RAR-Replace | 250 |

所有组共享初始 250 点和网络 seed。`R250`、`C250` 的每次替换使用同一候选池、同一替换次数和同一覆盖约束。`BR250` 延后到 B250 和 C250 均完成后再决定是否运行。

### 3.2 增点补充矩阵

比较 `250→260/270/300` 的 RAR-Add、Random-Add 和 Fixed-Continuous。增点实验统一使用 fixed-mass residual loss，另保留 legacy SSE 作为权重效应对照。

## 4. 分阶段代码实施

### Phase 0：冻结基线

将 `code/sr_pinn_rk/configs/burgers_q50_seed42_n250.yaml` 及 `code/sr_pinn_rk/outputs/burgers_q50_seed42_n250` 视为外部只读的 `A250-paper`。不新建 `A250-unified`，不移动、不覆盖、不重新训练该基线。增强配置通过自动测试验证训练数据、初始采样、模型与优化预算逐字段继承 A250。

验收：A250 原输出保持完整；B/R/C/D 的非增强参数与 A250 一致。

### Phase 1：资源安全层

先修改 `code/common_tf/src/experiments/run_enhanced_sr_train.py` 和 `code/common_tf/src/optim/lbfgsb.py`：

- RAR 候选池按 `candidate_chunk_size=128` 分块，块结果立即转 CPU 标量；
- Gradient 使用确定性 `gradient_microbatch_size=25/50`，累加参数梯度后单次更新；
- L-BFGS 增加可配置 `maxcor`，先验证 50，再统一评估 20；
- 每个 seed 独立子进程串行运行；
- Adam 每 100 步、L-BFGS-B 每 50 次迭代、每个区间写 checkpoint；
- 训练历史改为 JSONL 流式追加；
- 增加内存软阈值，接近阈值时保存并退出；
- TensorFlow tape、RAR 临时张量和 batch 在区间末显式释放。

验收：基础可加和损失的分块/微批与整批在小样例上的 loss 和参数梯度一致；固定候选池下分块与整批的 top-k 选择一致；单区间运行无 OOM。带全局归一化的损失暂不进入主线，需单独验证。

### Phase 2：Teacher 与残差重构

在增强训练器中维护冻结 teacher；连续 RAR 点使用 teacher 的函数值，Gradient 使用 teacher 的一阶空间导数。残差实现统一提供：

```text
residual_stack()
residual_x_stack()
final_residual()
```

正确公式必须包含 `-u_n,x`。代码保留自动微分实现作为小 `q` oracle；实际 profiling 表明 `q=50` 的三阶自动微分参数图在当前机器上不可接受，因此正式 B250/D250 使用带显式 `u_n,x` 的中心有限差分，microbatch=25。该选择不降低 q、点数、网络或训练轮数。

验收：teacher 固定点标签与旧实现一致；`r_x` 与中心差分一致；关闭 Gradient 时不构造高阶 Gradient 图。

### Phase 3：Gradient 选择

依次运行：

1. 用小张量测试 `G-all`，确认全部 RK stage 导数实现正确；
2. 用 `q=50` profiling 判定自动微分内存与时间可行性；
3. 以有限差分 `G-final` 作为正式 B250/D250，固定 `epsilon=1e-3`、`weight=1e-3`、microbatch=25；
4. Gradient 只在 Adam 启用，L-BFGS-B 使用与 A250 相同的基础目标；
5. G-all、风险加权和其他 optimizer policy 只在主矩阵有正向证据后作为补充消融，不与主实验混跑。

调参只使用 3 个 seed，候选权重为 `1e-4` 到 `1e-1`；正式 seed 不重新选权重。若 G-all 超过资源软上限，不再扩大其正式实验规模。

验收：至少一个主指标在多 seed 下改善，且没有明显恶化最大单步误差或最大绝对误差；否则保留 Gradient 作为负结果，不强行并入 D。

### Phase 4：RAR-Replace

RAR 每次从固定候选池得到 all-stage RMS、final 和 max-stage 三类 score，先以 all-stage RMS 为默认。每次从 250 点中删除低效点，再加入高分候选点：

- 保护左右边界和覆盖锚点；
- 设置最小间距和最大空洞约束；
- 候选—旧点距离 `1e-4`，批内选择距离 `1e-2`，使用 greedy diversity 防止候选点聚簇；
- 每个区间重置到原始 250 点；
- RAR 只在 Adam 中触发，进入 L-BFGS 后冻结点集。

主线固定以下预算：每个区间从 250 点开始，Adam 第 500、1000 步各替换 10 点，每区间最多替换 20 点，进入 L-BFGS 后冻结点集。A250 已完成；依次串行运行 `B250/R250/C250/D250`。Random-Replace 与 RAR-Replace 使用确定性的同源候选生成 seed。

验收：点数始终为 250；无近重复；RAR 优于 Random-Replace 的结论在配对 seed 上稳定。

若正式 C250 在后期出现“第 1000 步换入困难点、350 次 L-BFGS 未充分适应”的现象，增加 `C250-500-800` 时机消融。该组只将第二次 RAR 从 Adam 1000 提前至 800，复用原第二候选池 seed，其余配置与 C250 完全一致；用于检验给新点保留 200 个 Adam step 能否改善长时误差。

增加 `C250-R50` 替换强度消融：保持 C250 的 Adam 500/1000 触发时机与全部其他参数，只将单次替换量由 10 增至 25，使每区间累计替换操作由 20 增至 50，总训练点数仍固定为 250。该组检验更强的高残差区域预算重分配能否改善全局与长时误差。

### Phase 5：增点与跨 PDE

在恒预算主实验锁定后，运行 RAR-Add 和 Random-Add 的 260/270/300 点曲线，报告等点数、等迭代和等时间三种比较。随后先复现 Allen-Cahn 固定基线，再复用同一框架；Heat equation 作为平滑负对照。

## 5. 评价和统计

主指标：排除初始 `t=0.1` 后的 global relative L2、最大单步 relative L2、终点误差、激波形成阶段误差、最大绝对误差和误差 AUC。机制指标：固定 monitor pool 上的 RK residual、residual gradient、采样覆盖、RAR 时间和总 wall-clock。

以 `E` 表示同一指标的误差，联合交互项为：

```text
I = log(E_D) - log(E_B) - log(E_C) + log(E_A)
```

只有同时满足 `E_D<E_B`、`E_D<E_C`，并且 `I` 在配对 seed 上稳定为负，才称为 Gradient 与 RAR 协同。报告均值、标准差、逐 seed 差值和 bootstrap 置信区间。资源有限时，3 个共享 seed 作为主统计最低要求；只有结果接近或不稳定时才增加 seed。

## 6. 资源执行顺序

```text
小张量单元测试
→ B250 单 seed
→ R250/C250 单 seed
→ D250 单 seed
→ 3 seed 筛选
→ 锁定配置
→ 正式 seed 串行补齐
→ RAR-Add
→ Allen-Cahn / Heat
```

禁止并行启动多个 TensorFlow 进程；禁止把 5000 个 RAR 候选一次送入高阶自动微分；禁止通过降低 n、q、网络或正式训练轮数规避 OOM。

## 7. 最终论文证据链

论文应按以下逻辑组织：先复现韦昌 SR-PINN-RK；再验证标准 Gradient；提出传播导向 Gradient；验证 RAR-Replace 在相同 250 预算下的采样价值；最后用 D250 分析联合效应；增点和跨 PDE 只作为外部有效性与资源关系证据。若某模块只改善局部指标或只在 Burgers 有效，应如实报告其适用边界。

## 待验证事项

1. 韦昌原文训练点选取细节和初始时刻需结合 PDF 原图或作者代码最终核对。
2. Gradient 论文的 RAR 参数不能直接照搬到 n250；本课题的 `RAR-Replace` 是针对参考网格饱和场景的适配方案。
3. 机器实际可用内存和 `maxcor` 的安全值需要 Phase 1 实测，不能预先假定。
4. Adam checkpoint 支持精确恢复；当前 SciPy L-BFGS-B 曲率历史不能完整序列化，中断后只能从当前权重重新建立曲率历史，并标记 `lbfgs_restarted=true`。此类运行默认不进入正式统计。

## 8. 2026-09-04 实现验收状态

- A250 基线目录未移动、未修改；旧增强实验已归档。
- B250/R250/C250/D250 正式配置已建立，自动测试确认其 q、250 点、网络与优化预算继承 A250。
- G-final microbatch 与整批的小样例 loss/参数梯度一致；分块 RAR 与整批评分一致。
- q=50、n=250 的单步 G-final profiling 峰值约 4.37 GB；5000 候选 RAR profiling 峰值约 4.65 GB。
- RAR-Replace 回归中成功替换 10 点后总点数仍为 250，批内新增点最小间距不小于 0.01，最大空洞不超过 3 个参考网格间距。
- 训练、恢复、流式日志、结果汇总和联合交互项计算均已落地。当前剩余工作是运行正式 B/R/C/D，而不是继续修改实现。
