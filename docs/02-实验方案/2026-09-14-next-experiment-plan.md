# 2026-09-14 后续实验执行清单

> ⚠️ **本方案已废止，勿再执行。** （标记于 2026-09-19）
>
> 废止原因：本方案设定 E1–E6 的门槛判定，但后续实测发现同一配置换随机种子后
> 最大相对误差跨越 3.74 倍（变异系数 0.66），而待检验的方法改进量级仅为种子噪声的
> 1/11 ~ 1/32。**单 seed 的筛选与判定不具备判别力**，E2–E6 全部暂缓。
>
> 替代文档：`2026-09-19-next-experiment-plan-revised.md`

## 1. 已完成结论

当前 seed 42 已完成 A250、B250、R250、C250-R20、C250-R50、C250-500/800 和 D250-R20。现有证据表明：

- RAR residual selection 明显优于 Random-Replace；
- C50 的 propagated L2 最低，但终点和最大误差恶化；
- C20 的最大单步与最大绝对误差较好，但总体略差 A；
- D 的终点误差略优于 A，但 propagated L2、AUC 和最大绝对误差不理想；
- 当前 Gradient 与 all-stage RAR 没有形成全面协同；
- 共同问题集中在 `t=0.4→0.5` 的高敏感推进阶段。

因此停止继续枚举 RAR 替换数量、提前触发时机或直接增加 Gradient 权重。

## 2. 后续实验顺序

### E1：C-final-R20

目的：只将 RAR score 从全部 RK stages 的 RMS 改为最终传播 residual 的绝对值。

```text
Gradient: off
RAR score: final
触发: 500/1000
每次替换: 10
总点数: 250
```

比较：C-final-R20 vs C20 vs A250。预计6–7小时。

继续门槛：至少改善 C20 的 propagated L2 或终点误差，且最大绝对误差不比 A 恶化超过5%。否则停止 final-score RAR 分支。

### E2：P250-w2 与 P250-w5 筛选

目的：提高最终传播 residual 在 RK residual loss 中的权重。先仅运行到 `t=0.6`，跨过共同转折点。

```text
P2: final residual weight = 2
P5: final residual weight = 5
Gradient: off
RAR: off
总点数: 250
```

预计每组到 `t=0.6` 约4小时。筛选基准为 A250 同前缀：

```text
propagated L2: 3.39306e-3
t=0.6 error:  3.14635e-3
max-step error: 4.77161e-3
max absolute error: 1.39403e-2
```

选择同时改善 propagated L2 与 `t=0.6` 误差的权重；若两者均未通过，则停止 P/PG/PR/PGR 路线，不继续完整运行。

### E3：P250-full

将 E2 选中的权重继续运行到 `t=0.9`。预计完整总耗时6–7小时。

通过门槛：propagated L2 和终点误差均低于 A250，最大单步和最大绝对误差恶化不超过5%。

### E4：PR250

仅在 P250-full 通过后运行：传播出口加权 + C-final-R20，不启用 Gradient。预计6–8小时。

比较 PR250 vs P250 与 C-final-R20，检验传播出口加权和 final-score RAR 是否互补。

### E5：PG250-early

仅在 P250-full 通过后运行：传播出口加权 + 历史单分量残差梯度增强，但 Gradient 只在 interval 0–2 启用。预计15–20小时。

比较 PG250-early vs P250，检验 Gradient 是否只在激波形成阶段有增益。若不优于 P250，停止 Gradient 分支。

### E6：PGR250

只有 PR250 或 PG250-early 至少一个通过，并且二者分别具有独立正向证据时才运行。预计15–22小时。

不得在看到结果后临时改变 RAR 数量、权重或启用区间。

## 3. 方法锁定后的验证

seed 42 仅作为开发 seed。最终候选锁定后，再运行：

1. 至少两个新增共享 seed 的对应基线；
2. 同样 seed 的最终候选方法；
3. 报告逐 seed 差值、均值、标准差和配对置信区间；
4. 最后再进入 Allen–Cahn 跨 PDE 验证。

不要现在为所有旧方案补 seed；这会消耗大量时间，却不会帮助锁定最终方法。

## 4. 当前最近一步

最近应先运行 E1：C-final-R20。该实验成本最低，且能直接回答 all-stage RAR 是否优化了不会直接传播的中间 stages。E1完成后再运行已经准备好的 P2/P5 `t=0.6` 筛选配置。

## 5. 2026-09-14 实现状态

- 传播出口加权损失已实现；`w_final=1` 保留原始求和路径，P2/P5使用保持总体尺度的加权公式；
- Gradient `enabled_intervals` 门控已实现，PG/PGR 配置只在 interval 0–2启用；
- final-score RAR 沿用已验证的分块候选计算和恒预算 Replace；
- C-final、P2/P5筛选、完整 P、PR、PG-early、PGR配置均已建立；
- 自动汇总工具 `code/enhance_sr_pinn_rk/src/experiments/compare_propagation.py` 已建立；
- 14项单元测试和4区间 PGR 状态机回归通过；
- 尚未启动任何新增正式实验。

## 待补充资料 / 待验证引用

- propagation-exit weighting 与 final-score RAR 是本项目针对 SR-PINN-RK 的适配，不应写成韦昌论文或原始 gPINN 论文已有方案；
- 所有门槛当前基于 seed 42 的开发结果，正式结论需要共享 seed 验证。
