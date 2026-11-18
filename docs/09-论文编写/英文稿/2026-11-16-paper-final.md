# Error Propagation and Key-Interval Intervention in Runge–Kutta Self-Regressive Physics-Informed Neural Networks: Effects and Limits of Gradient Constraints

**Manuscript draft**: 16 November 2026  
**Status**: English research-paper draft. Author, funding, and target-journal information remain to be added.

## Abstract

Runge–Kutta self-regressive physics-informed neural networks (SR-PINN-RK) use the prediction from a previous time interval as the training input for the next interval, enabling multi-step prediction for time-dependent partial differential equations. This self-regressive structure creates a reliability problem that is different from single-interval PINN error: state error, inherited parameter trajectories, and interval optimization error can interact and propagate through the rollout. This paper studies the propagation channels, key intervention times, and applicability limits of residual-gradient enhancement in SR-PINN-RK.

We first use controlled previous-state replacement, phase correction, and parameter reinitialization to separate state and parameter effects. We then compare early, key, and late residual-gradient interventions on Burgers' equation and add a time-matched extra-optimization baseline to control for computational budget. A reference-free indicator based on the spatial gradient of the previous predicted state is evaluated under multiple Burgers viscosities, on the Allen–Cahn equation, and on a smooth heat-equation negative control. Finally, a conditional local error recursion and finite-perturbation empirical envelope are constructed and compared with an adapted public temporal-decomposition PINN framework.

The results show that the previous predicted state is a direct error-propagation channel, while a lower physical residual does not necessarily imply a lower next-step state error. On the nominal Burgers configuration, intervention in the key interval consistently outperforms early and late intervention across five confirmation seeds. However, extra ordinary optimization is generally at least as effective as residual-gradient enhancement under comparable wall-clock cost, and gradient benefits depend on viscosity and equation type. The reference-free indicator selects different intervention intervals for the tested Burgers viscosities but does not transfer as a universal cross-equation threshold. Allen–Cahn and heat-equation experiments provide explicit failure and non-triggering boundaries. The local analysis supports a conditional recursion and finite-perturbation empirical response, rather than a rigorous global error bound. The contribution is therefore a propagation and intervention analysis framework for SR-PINN-RK, rather than a claim that gradient enhancement is universally optimal.

**Keywords**: physics-informed neural networks; Runge–Kutta; self-regressive time stepping; error propagation; key interval; gradient enhancement; temporal decomposition

## 1. Introduction

Physics-informed neural networks (PINNs) incorporate differential-equation residuals and initial or boundary conditions into a differentiable optimization problem. Discrete-time PINN-RK methods combine implicit Runge–Kutta discretization with neural networks, while SR-PINN-RK uses the prediction from one time interval to construct the input state of the next interval.

The self-regressive mechanism introduces a reliability problem. Later intervals do not start from the exact solution, and network parameters are often inherited from the preceding interval. A model can therefore reduce a discrete physical residual while remaining on a state trajectory that is already displaced from the reference trajectory. Sharp gradients, shock formation, and interface contraction can amplify such displacements.

Existing gradient-enhanced PINN studies mainly address continuous-time PINNs. Existing long-time PDE studies often focus on rollout accuracy without separating state propagation, parameter inheritance, and interval optimization. For SR-PINN-RK, three questions remain central: how previous-state and parameter-path errors affect later intervals; which interval is worth intervening in; and whether residual-gradient enhancement provides a benefit independent of simply spending more optimization steps.

This paper addresses these questions. The formal experiments do not support the strong claim that gradient enhancement is universally better than other training strategies. Instead, the paper focuses on propagation mechanisms, intervention timing, mechanism comparison, and applicability limits.

The contributions are:

1. Controlled state and parameter experiments that identify propagation channels in SR-PINN-RK.
2. A unified comparison of physical residuals, previous-state errors, phase shifts, and next-step errors.
3. Five-seed early/key/late intervention experiments with a time-matched extra-optimization baseline.
4. A reference-free key-interval indicator based on the spatial gradient of the previous predicted state.
5. A conditional local recursion and finite-perturbation empirical analysis with explicit failure cases.
6. A task-adapted formal comparison with a public temporal-decomposition PINN framework, including parameter and cost reporting.

## 2. Related Work

### 2.1 PINNs and discrete-time PINN-RK

PINNs solve PDE-constrained optimization problems by combining residual, initial-condition, and boundary-condition losses. PINN-RK methods predict Runge–Kutta stage states and a terminal state over a time interval. SR-PINN-RK reduces the output burden of a single network by recursively using predicted states as later training inputs. This design improves the practical scalability of multi-step prediction but makes training errors part of the next interval's input.

### 2.2 Gradient enhancement and causal temporal training

Gradient-enhanced PINNs add spatial derivatives of the residual to the training objective. In this work, the gradient term is applied to the complete q+1 dimensional discrete RK residual vector. Causal and temporal-decomposition PINNs instead improve optimization order through temporal weighting, temporal windows, or separate networks. They are treated here as related methods and external comparisons, not as identical objectives.

### 2.3 Gap addressed by this work

The present study combines previous-state labels, inherited parameters, key-interval gradient intervention, time-matched optimization, seed-paired evaluation, and cross-equation boundary analysis in one SR-PINN-RK propagation study.

## 3. Method

### 3.1 SR-PINN-RK interval update

For interval n, the network predicts q Runge–Kutta stage states and one terminal state, denoted by U_i(x). The discrete residual vector is

$$
r_i(x)=U_i(x)+\Delta t\sum_j a_{ij}\mathcal{N}[U_j](x)-u_n(x),\qquad i=1,\ldots,q+1.
$$

Here, u_n is the previous predicted state at the beginning of the interval. The initial interval uses the known initial state, whereas later intervals use the prediction produced by the preceding training interval. The base loss is

$$
L_{\mathrm{base}}=\sum_m\sum_i r_i(x_m)^2+L_{\mathrm{boundary}}.
$$

The experiments use an implicit q=50 Runge–Kutta scheme and a three-hidden-layer, 50-neuron-per-layer Tanh network. Formal SR-PINN-RK runs use 250 spatial points per interval and eight time intervals.

### 3.2 Conditional propagation decomposition

Let F_n denote the exact PDE propagation map from t_n to t_(n+1), and let Phi_n(v; theta_n) denote the neural propagation result produced by the fixed network, inherited parameters, and fixed optimization schedule when initialized from state v. Then

$$
\hat{u}_{n+1}=\Phi_n(\hat{u}_n;\theta_n),\qquad u_{n+1}=F_n(u_n).
$$

With $e_n=\hat{u}_n-u_n$, define the mixed interval error

$$
r_n=\Phi_n(u_n;\theta_n)-F_n(u_n).
$$

This gives the exact identity

$$
e_{n+1}=\left[\Phi_n(\hat{u}_n;\theta_n)-\Phi_n(u_n;\theta_n)\right]+r_n.
$$

If Phi_n is locally Lipschitz in the relevant state neighborhood,

$$
\lVert e_{n+1}\rVert\le L_{u,n}\lVert e_n\rVert+\lVert r_n\rVert.
$$

The term r_n mixes inherited-parameter effects, representation error, and interval optimization error. Finite-direction parameter responses are not mechanically added to this term, because that can double count the same parameter-path effect. The empirical responses are not interpreted as global Lipschitz constants.

### 3.3 Complete discrete residual-gradient enhancement

The gradient-enhanced objective is

$$
L_G=\sum_m\sum_i\left(\frac{\partial r_i(x_m)}{\partial x}\right)^2,\qquad
L_{\mathrm{total}}=L_{\mathrm{base}}+w_G L_G.
$$

The formal configuration freezes w_G = 0.001 and a finite-difference step of 0.001. The gradient term is enabled only during Adam in the selected interval; it is disabled in later intervals and in L-BFGS. The derivative of the previous state is included in the residual derivative.

### 3.4 Reference-free key-interval indicator

At the beginning of an interval, the following state-only indicator is computed:

$$
C_n=\Delta x\,\frac{\max_x\left|\partial_x\hat{u}_n\right|}{\max_x\left|\hat{u}_n\right|}.
$$

A first-crossing rule is frozen during development and evaluated without reference solutions or true errors. The threshold is not retuned on confirmation seeds or other PDEs.

## 4. Experimental Design

### 4.1 Equations and data

Three one-dimensional equations are used:

- Burgers' equation: main propagation experiment, with nominal viscosity 0.01/pi and additional viscosities 0.005/pi and 0.02/pi.
- Allen–Cahn equation: nonlinear-interface cross-equation experiment with diffusion 10^-4, reaction coefficient 5, and periodic boundaries.
- Heat equation: analytic smooth negative control.

All experiments use common evaluation grids and reference solutions within each equation. An independent high-accuracy spectral reference is also used to cross-check the Burgers benchmark; its final-time relative difference from the public reference is 2.29×10^-4.

| Equation | Role | Formal seeds | Main comparisons |
|---|---|---:|---|
| Burgers, ν=0.01/π | Propagation and timing | 5 | Early, key, and late gradient intervention; extra ordinary optimization |
| Burgers, ν=0.005/π and 0.02/π | Parameter boundary | 3 each | Reference-free trigger, gradient intervention, extra ordinary optimization |
| Allen–Cahn | Cross-equation interface test | 5 | Fixed candidate interval gradient and extra optimization |
| Heat | Smooth negative control | 3 | Non-trigger check, forced gradient, extra optimization |

### 4.2 Seeds and checkpoint-paired branching

Development seeds freeze indicators and perturbation scales. Confirmation seeds are used once for formal validation. Gradient and extra-optimization branches start from the same baseline checkpoint. Results are reported per seed, not only as averages. Configurations and checkpoints are retained.

### 4.3 Metrics

The metrics are time-resolved relative L2 error, common-window error-curve area, endpoint error, phase or interface measures, wall-clock time, peak process memory, parameter count, and checkpoint matching error. The formal temporal-decomposition comparison additionally records actual optimization calls per interval.

## 5. Results

### 5.1 Propagation channels and residual decoupling

Previous-state replacement, phase correction, and parameter reinitialization show that previous-state error directly enters the next interval. The effect of parameter inheritance depends on the current state and the preceding optimization trajectory. In later intervals, rankings by physical residual and next-step true error are unstable; some development intervals have correlations close to zero or negative. Figure 3 separates development and confirmation panels for final interval residual versus error one interval later.

Thus, a lower current physical residual cannot be used as a standalone indicator of a safer long-time rollout. Previous-state error and phase shift are more informative in the later intervals. 
![Figure 3: Residual versus next-step error](../图表/图3-残差与下一步误差散点图.png)

### 5.2 Intervention timing

Across five confirmation seeds for nominal Burgers, key-interval gradient intervention produces lower common-window area and endpoint error than both early and late intervention. The direction is consistent for all five seeds. Early intervention occurs before the rapid shock-formation transition and is not consistently useful; late intervention can only repair part of the already formed state error. 
![Figure 1: Formal error trajectories](../图表/图1-正式实验误差曲线.png)

### 5.3 Time-matched ordinary optimization

Increasing ordinary optimization in the key interval improves the original baseline for all five confirmation seeds and outperforms the key-gradient branch for four of five seeds. Its mean wall-clock time is about 6.25% lower than the gradient branch. Therefore, the long-time improvement of the gradient branch cannot be attributed independently to residual-gradient information; extra optimization is a required fair baseline.

| Nominal Burgers arm | Area improvement | Endpoint improvement | Seeds improved |
|---|---:|---:|---:|
| Key-interval gradient | 59.06% | 58.23% | 5/5 |
| Extra ordinary optimization | 62.31% | 62.45% | 5/5 |

The table uses the common t=0.6–0.9 window; full per-seed values are retained as supplementary data in the paper-materials directory.

### 5.4 Viscosity dependence

The reference-free indicator selects t=0.4→0.5 for the lower viscosity and t=0.5→0.6 for the higher viscosity. At low viscosity, the gradient branch improves all three seeds; at high viscosity, it improves none of the three area metrics. Extra ordinary optimization improves all six new-viscosity combinations. The key interval is therefore parameter-dependent, and gradient benefit is not universal across viscosity.

### 5.5 Allen–Cahn and heat-equation boundaries

For formal Allen–Cahn experiments, both gradient and extra-optimization branches improve three of five seeds and degrade two. There is no stable time-matched winner. Applying the development threshold strictly to the formal states triggers the fixed candidate interval in only two of five seeds, so automatic cross-equation transfer is not established.

The heat-equation indicator does not trigger for any of the three seeds. Forced interventions do not produce a stable benefit, supporting an on-demand gate rather than unconditional extra computation for smooth evolution.

### 5.6 Temporal-decomposition comparison

A task-adapted implementation of a public dtPINN framework is evaluated on two equations, three seeds, and two training arms. The arms are eight-interval sequential training and one full-time-domain network in the same framework. The Burgers full-domain arm outperforms the sequential arm for all three seeds. The sequential arm outperforms the full-domain arm for all three Allen–Cahn seeds. Nevertheless, the sequential arm remains less accurate than the present SR-PINN-RK baseline on all six formal seeds.

Because the arms have different parameter counts, initial-condition fitting errors, and actual optimization paths, this result is an equation-dependent accuracy–cost comparison rather than a universal method ranking or a one-factor causal ablation. 
![Figure 4: Formal dtPINN comparison](../图表/图4-dtPINN正式对照误差曲线.png)

| Equation | Training arm | Mean endpoint error | Mean error-curve area | Direction across seeds |
|---|---|---:|---:|---|
| Burgers | Sequential decomposition | 0.10977 | 0.03611 | Full-domain arm better for 3/3 |
| Burgers | Full-domain standard | 0.01735 | 0.00726 | — |
| Allen–Cahn | Sequential decomposition | 0.03411 | 0.01252 | Sequential arm better for 3/3 |
| Allen–Cahn | Full-domain standard | 0.43976 | 0.19598 | — |

Full per-seed values and paired ratios are retained as supplementary data; the Markdown table above is the table used in the manuscript.

## 6. Conditional Local Analysis

On nine Burgers development combinations, the mixed interval-error proxy obtained from an exact previous state and inherited parameters has a Spearman correlation of 0.917 with the next-step true error. A previous additive empirical score covers eight of nine combinations but overestimates the median error by about 2.03 times, and finite-direction parameter responses have unstable rankings. The paper therefore uses the two-term conditional recursion and explicitly treats the mixed interval term as non-identifiable from the current experiments. ![Figure 2: Local error proxy](../图表/图2-局部误差代理散点图.png)

![Figure 3: Residual decoupling](../图表/图3-残差与下一步误差散点图.png)

## 7. Discussion

The results support four observations. First, the main long-time risk in an autoregressive PINN is the displacement of the previous state, not merely the current residual. Second, the key interval is a transition window in which local error formation and cross-interval transfer interact. Third, both gradient enhancement and extra ordinary optimization can change the state entering later intervals, but their effects depend on equation, parameter, and optimization trajectory. Fourth, smooth problems do not justify unconditional gradient intervention.

The study also has clear limitations. The modern-method comparison is a task adaptation of a public framework rather than an exact reproduction of its best published configuration. The two temporal-decomposition arms have different parameter counts and initial-condition fitting behavior. The local analysis is restricted to fixed configurations and finite perturbations; it does not prove global convergence or a rigorous global error bound. All problems are one-dimensional, so two-dimensional and larger-resource conclusions remain open.

## 8. Conclusions

This paper studied error propagation and key-interval intervention in SR-PINN-RK. Controlled experiments show that previous state, phase shift, and inherited parameter paths jointly influence later prediction, and that physical residual alone is not a reliable long-time risk indicator. On nominal Burgers, key-interval gradient intervention has a consistent timing advantage over early and late intervention. However, time-matched ordinary optimization is usually stronger, and gradient benefit does not transfer universally across viscosity or equation type. The reference-free state indicator identifies different candidate intervals within the tested Burgers viscosity range, while Allen–Cahn and heat experiments expose its transfer and triggering limits. Conditional local recursion and finite-perturbation analysis provide an explanation framework but not a rigorous global error bound.

The contribution is a propagation and intervention-boundary framework for autoregressive physics-informed neural networks, together with paired multi-seed protocols and reproducible evidence rather than a claim of universal gradient-enhancement superiority.

## References (to be checked against final journal style)

1. Raissi M., Perdikaris P., Karniadakis G. E. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 2019, 378: 686–707.
2. Wei C. et al. 基于 Runge-Kutta 的自回归物理信息神经网络求解偏微分方程. 力学学报, 2024, 56(8): 2482–2493.
3. Yu J., Lu L., Meng X., Karniadakis G. E. Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems. Computer Methods in Applied Mechanics and Engineering, 2022, 393: 114823.
4. Penwarden M., Jagtap A. D., Zhe S., Karniadakis G. E., Kirby R. M. A unified scalable framework for causal sweeping strategies for physics-informed neural networks and their temporal decompositions. Journal of Computational Physics, 2023, 493: 112464.
5. PredictiveIntelligenceLab. JAX-PI: Physics-informed neural networks in JAX. GitHub repository, accessed 2026-11-16.
6. mpenwarden. dtPINN: Unified temporal propagation strategies for physics-informed neural networks and their decompositions. GitHub repository, commit 8fb93d0, accessed 2026-11-16.
