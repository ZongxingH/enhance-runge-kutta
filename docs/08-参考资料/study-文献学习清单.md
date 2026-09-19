# 学习清单

要把这个课题真正吃透，至少要补三块知识：`PDE/数值分析`、`PINN基础`、`课题直接相关方法`。


## 1. 需要掌握的核心知识

1. 含时 PDE 基础：

   初值条件、边界条件、Burgers 方程的物理意义、PDE 残差的含义。

2. 数值时间推进：

   Runge-Kutta 方法、单步预测、多步滚动预测、自回归误差累积。

3. PINN 基础：

   网络输入输出、物理残差损失、初值损失、边界损失、自动求导。

4. PINN 训练难点：

   不同损失项失衡、训练震荡、梯度病态问题。

5. 本课题相关改进方法：

   梯度增强 gPINN、RAR 自适应采样、SR-PINN-RK。


## 2. 建议阅读顺序

### 2.1. PINN 总纲

1. Raissi, Perdikaris, Karniadakis, 2019

   `Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations`

2. 链接：

   https://doi.org/10.1016/j.jcp.2018.10.045

3. 主要学习内容：

   PINN 的基本思想。

   连续时间 PINN 和离散时间 PINN 的基本框架。

4. 参考来源：

   https://www.sciencedirect.com/science/article/pii/S0021999118307125

   https://www.osti.gov/pages/biblio/1595805


### 2.2. 物理信息机器学习综述

1. Karniadakis et al., 2021

   `Physics-informed machine learning`

2. 链接：

   https://doi.org/10.1038/s42254-021-00314-5

3. 主要学习内容：

   物理信息机器学习领域全貌。

   常见方法、局限性以及 PINN 的典型训练困难。

4. 参考来源：

   https://www.nature.com/articles/s42254-021-00314-5


### 2.3. 课题直接基线：SR-PINN-RK

1. Wei Chang et al., 2024

   `Self-regressive physics-informed neural network based on Runge-Kutta method for solving partial differential equations`

2. 链接：

   https://doi.org/10.6052/0459-1879-24-106

3. 主要学习内容：

   `SR-PINN-RK` 的核心思想。

   为什么它适合多时间步长预测。

   论文中对 Allen-Cahn 和 Burgers 方程的处理方式。

4. 参考来源：

   https://pubs-en.cstam.org.cn/article/doi/10.6052/0459-1879-24-106

5. 当前复现口径记录：

   论文实现以式(2)和式(5)作为直接依据，不再以式(14)单独定实现。

   统一采用 `q+1` 个输出共同进入 `a_{ij}` 约束的写法：

   \[
   u_i^n := u^{n+c_i} + \Delta t \sum_{j=1}^{q+1} a_{ij} \mathcal{N}[u^{n+c_j}],
   \quad i=1,\dots,q+1
   \]

   对应 `SSE_n` 统一解释为：

   \[
   SSE_n =
   \sum_{i=1}^{q+1}\sum_{m=1}^{N_n}
   \left|
   u^{n+c_i,m}
   + \Delta t \sum_{j=1}^{q+1} a_{ij}\mathcal{N}[u^{n+c_j,m}]
   - \hat{u}^{n,m}
   \right|^2
   \]

   论文中 `SSE_n` 排版里出现的内外层重复 `j`，后续不再单独讨论，统一按上式理解。

   `a_{ij}` 不作特殊扩展解释，按标准 RK 系数矩阵口径实现；当前代码中的统一系数表按这一口径固定。


### 2.4. 梯度增强方法：gPINN

1. Yu, Lu, Meng, Karniadakis, 2022

   `Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems`

2. 链接：

   https://doi.org/10.1016/j.cma.2022.114823

3. 主要学习内容：

   gPINN 的损失函数怎么构造。

   为什么残差梯度项有助于提高预测精度。

   gPINN 与 RAR 结合的思路。

4. 参考来源：

   https://www.sciencedirect.com/science/article/abs/pii/S0045782522001438


### 2.5. 自适应采样方法：RAR

1. Mao, Meng, 2023

   `Physics-informed neural networks with residual/gradient-based adaptive sampling methods for solving partial differential equations with sharp solutions`

2. 链接：

   https://doi.org/10.1007/s10483-023-2994-7

3. 主要学习内容：

   为什么 sharp solution 难学。

   基于残差和梯度的自适应采样为什么有效。

   如何设计补点策略。

4. 参考来源：

   https://link.springer.com/article/10.1007/s10483-023-2994-7


### 2.6. PINN 训练难点

1. Wang, Teng, Perdikaris, 2021

   `Understanding and Mitigating Gradient Flow Pathologies in Physics-Informed Neural Networks`

2. 链接：

   https://doi.org/10.1137/20M1318043

3. 主要学习内容：

   为什么 PINN 难训练。

   为什么不同损失项会失衡。

   如何理解梯度病态问题。

4. 参考来源：

   https://www.researchgate.net/publication/354486143_Understanding_and_Mitigating_Gradient_Flow_Pathologies_in_Physics-Informed_Neural_Networks


## 3. 阅读重点

### 3.1. 读 PINN 2019 时重点看

1. PINN 的损失函数如何构造。
2. 连续时间模型和离散时间模型的区别。
3. Runge-Kutta 与 PINN 结合的基本方式。


### 3.2. 读 SR-PINN-RK 论文时重点看

1. 网络结构。
2. 时间推进方式。
3. 自回归预测流程。
4. 实验设置和评价指标。


### 3.3. 读 gPINN 论文时重点看

1. 新增了哪些梯度项。
2. 梯度增强项如何并入损失函数。
3. 梯度增强对精度提升的作用机制。


### 3.4. 读 RAR 论文时重点看

1. 如何筛选高残差点。
2. 如何迭代补点。
3. 为什么自适应采样比固定采样更有效。


### 3.5. 读训练难点论文时重点看

1. 为什么 PINN 会出现训练震荡。
2. 为什么某些损失项下降很慢。
3. 如何理解损失权重调整的重要性。


## 4. 时间有限时的最小阅读集

如果时间有限，优先阅读以下 4 篇：

1. PINN 2019
2. SR-PINN-RK 2024
3. gPINN 2022
4. Adaptive Sampling 2023
