# 后续实验计划：从开发结论到正式配对确认

**日期**：2026-10-08
**依据**：

- `docs/01-课题定义/2026-09-19-thesis-proposal-revised.md`
- `docs/04-实验结论/2026-10-08-残差梯度增强阶段总结与开题对齐.md`
- `docs/04-实验结论/2026-09-29-t05后退化根因验证结论.md`

**当前阶段**：误差传播机制开发验证已完成；正式多 seed 配对确认尚未完成。

**正式 seed 面板已冻结**：

```text
S_formal = {101, 1009, 5003, 12007, 65537}
```

面板记录见 `code/enhance_sr_pinn_rk/configs/formal_seed_manifest.json`。这5个seed未参与当前梯度权重、门控策略或RAR配置选择。除外部状态变化导致的运行失败外，正式面板不得替换或按结果筛选。

阶段A配置已生成于 `code/enhance_sr_pinn_rk/configs/formal_gradient/`，每个seed包含A基线和B残差梯度增强两份配置。

## 一、已冻结的事实

当前已由受控实验确认：

1. `t=0.5` 后的共同退化不是 RAR 造成的；关闭 RAR 的基线也出现同一现象。
2. teacher 状态误差会直接进入下一时间区间；exact `u_start` 在5个开发seed上都改善 `t=0.6`。
3. 激波相位漂移是高误差路径的重要组成，但不是全部状态误差。
4. 参数继承对前序轨迹质量具有条件性作用。
5. 在 interval 3（`t=0.4 -> 0.5`）使用完整残差梯度增强，`w_G=0.001`、Adam-only、RAR关闭，完整8区间 seed42 开发结果为：总体相对L2 `-6.23%`，终点误差 `-10.82%`，AUC `-8.63%`。
6. 该开发方法改善主要来自中段和远场；`t>=0.6` 激波区仍有局部退化。
7. 连续在 interval 3、4 使用梯度增强没有稳定优于只在 interval 3 使用，且中段误差副作用更明显。

因此当前正式候选固定为：

```yaml
gradient:
  enabled: true
  enabled_intervals: [3]
  method: finite_difference
  epsilon: 1.0e-3
  target: all_residuals
  weighting: none
  normalize: none
  weight: 0.001
  microbatch_size: 25
  apply_to_lbfgs: false

rar:
  enabled: false
```

seed42 已用于候选选择，只能作为开发seed，不能进入正式确认统计。

## 二、实验总顺序

```text
阶段 A：冻结残差梯度增强，完成新seed的完整A/B配对确认
    ↓ 通过后
阶段 B：冻结RAR配置，完成新seed的R/C配对确认
    ↓ 两条独立方法线均有结果后
阶段 C：运行D联合方法，分析梯度增强与RAR交互
    ↓ 资源允许
阶段 D：Allen-Cahn跨PDE补充验证，热传导平滑负对照
```

任何阶段未达到门槛，都停止向下一阶段扩展，并按开题报告要求报告负结果或有效边界。

## 三、阶段 A：残差梯度增强正式配对确认

### 3.1 实验臂

对每个新的冻结seed运行两条完整8区间配置：

| 臂 | 梯度 | RAR | 作用区间 | 用途 |
|---|---|---|---|---|
| A | 关闭 | 关闭 | - | 统一训练器基线 |
| B | 完整残差梯度，`w_G=0.001` | 关闭 | interval 3 | 梯度增强独立贡献 |

除梯度开关外，A/B必须逐字段一致：数据、250点抽样、网络、seed、Adam/L-BFGS预算、资源配置和评估口径全部相同。

### 3.2 seed原则

- 正式seed固定为 `S_formal = {101, 1009, 5003, 12007, 65537}`；
- A/B/R/C/D全部使用同一组 `S_formal`，形成完整配对面板；
- 每个正式seed至少完成一条A基线和对应方法臂；
- seed42、3407、10086、7、2024已经参与开发或配置选择，不作为正式确认集；
- 正式seed面板先冻结，再生成A/B/R/C/D配置；
- 某个任务失败时只能恢复或用相同配置重跑，不得因为结果方向替换seed；
- 不根据正式seed结果重新选择 `w_G` 或门控区间；
- 若正式A/B完成后修改方法定义，原面板上的新配置只能作为探索性结果，需另行冻结确认面板。

### 3.3 配置生成要求

每个新seed只允许修改：

```text
experiment.name
experiment.output_dir
experiment.seed
model.seed
```

B配置额外启用冻结的 `enhancement.gradient`，A配置保持全关。不得修改RAR、优化器预算或网络结构。

同一seed的A/B/R/C/D必须共享：

- `experiment.seed` 与 `model.seed`；
- 初始250点抽样；
- 网络结构与初始化规则；
- Adam/L-BFGS预算；
- 参考数据与评估口径。

### 3.4 评价指标

主指标：

- 论文式逐时间步相对L2均值与最大值；
- propagated relative L2；
- 终点相对L2；
- 误差AUC；
- 最大绝对误差。

机制指标：

- 每个时间步激波零交叉偏移；
- 激波区、中段、远场RMS；
- interval 3结束状态误差；
- 梯度损失、基础残差、边界损失及其比例。

资源指标：

- Adam、L-BFGS和总wall clock；
- 峰值内存；
- 是否达到L-BFGS迭代上限。

### 3.5 通过门槛

阶段A通过需要同时满足：

1. 至少5对A/B均完整结束且无NaN/OOM；
2. 配对总体指标方向大体一致，不依赖单个高误差seed；
3. bootstrap 95%置信区间不包含0，或至少明确记录“未达到统计门槛”的负结果；
4. 终点误差、AUC和最大绝对误差不能系统性退化；
5. 激波区改善不能以中段/远场严重恶化为代价；
6. 资源成本能够接受，并在论文中如实报告。

如果阶段A未通过，论文贡献定位为“误差传播机制和残差梯度增强有效边界”，不继续运行D联合矩阵。

### 3.6 运行命令模板

使用增强项目包装入口，不直接调用 `code/common_tf/src/experiments/run_enhanced_sr_train.py`：

```bash
python code/enhance_sr_pinn_rk/src/experiments/run_train.py \
  --config <冻结的A或B配置路径>
```

所有seed串行运行。输出必须包含 `config.resolved.json`、`train_history.jsonl`、`prediction.npy`、`eval_metrics.json` 和完整checkpoint。

## 四、阶段 B：RAR独立配对确认

阶段B只在阶段A完成统计判定后启动；若阶段A为负结果，RAR仍可作为独立机制线，但必须明确不与梯度增强联合。

### 4.1 实验臂

| 臂 | 残差梯度 | 采点 | 用途 |
|---|---|---|---|
| A | 关闭 | 固定250点 | 基线 |
| R | 关闭 | Random-Replace，恒250点 | 换点本身对照 |
| C | 关闭 | Residual-Replace，恒250点 | RAR独立贡献 |

RAR正式候选使用已开发配置的时序和数量：

```yaml
strategy: replace
update_adam_steps: [300, 600]
add_points: 10
add_points_by_trigger: {adam_step_300: 15}
max_points: 250
reset_each_interval: true
```

由于固定参考网格接近饱和，保持恒预算Replace，不切换为Add。

### 4.2 评价与门槛

除阶段A全部指标外，增加：

- 新点在激波层的重合率；
- 删除点与新增点的空间分布；
- 每次换点loss跳升和恢复步数；
- 中段和远场区域误差变化。

C必须相对A表现出可解释的残差覆盖改善；若总体误差没有统计改善，应报告“机制正确但长期收益未确认”，不把局部残差改善写成全局精度提升。

## 五、阶段 C：联合方法D

只有阶段A和阶段B都完成独立评估后，才在同一 `S_formal` 面板上运行：

```text
D = 残差梯度增强 + Residual-Replace
```

D必须逐字段继承：

- Gradient字段与B完全一致；
- RAR字段与C完全一致；
- 只增加两个模块的联合开关。

联合效应使用：

```text
I = log(E_D) - log(E_B) - log(E_C) + log(E_A)
```

只有在共享seed上稳定出现 `I<0`，才称为协同；否则只报告独立改善或无协同。

## 六、阶段 D：跨PDE补充

资源允许时再运行：

1. Allen-Cahn：验证残差梯度增强和RAR是否能迁移到多界面问题；
2. 热传导：作为平滑负对照，检查增强方法是否无条件增加成本或破坏精度。

跨PDE实验不能替代Burgers主实验的多seed统计完整性。

## 七、当前明确不做的实验

在正式A/B配对完成前，不运行：

- 连续所有区间启用残差梯度；
- 梯度进入L-BFGS的5-seed长实验；
- 再次搜索更多梯度权重；
- 梯度增强+RAR联合方法；
- teacher相位校正、奇对称网络或多区间联合优化作为第三条方法线。

这些方向要么已经在开发集上显示副作用，要么超出当前开题报告主线。

## 八、正式报告要求

最终论文必须区分三类证据：

1. **开发证据**：seed42及已参与配置选择的5个seed，用于机制分析和冻结配置；
2. **正式确认**：未参与配置选择的新seed配对统计；
3. **历史探索**：旧单分量梯度、连续梯度、旧RAR时序和作废单区间实验。

所有结论报告时必须注明seed集合、训练点、配置版本、评价口径和是否使用参考状态干预。
