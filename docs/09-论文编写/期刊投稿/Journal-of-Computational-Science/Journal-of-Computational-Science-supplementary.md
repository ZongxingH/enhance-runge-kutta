# Supplementary Results for Journal of Computational Science Manuscript


&nbsp;&nbsp;Table S1 reports run-wise area improvements and post-intervention training times for the two new Burgers viscosities, Allen-Cahn, and heat. Positive values indicate lower error relative to the paired baseline. Training time starts at the intervention interval. Evaluation windows are specified in Section 4.4; absolute areas are not pooled across equations.

**Table S1. Run-wise area improvements and post-intervention training times outside reference-viscosity Burgers**

| Equation | Run ID | Gradient improvement/% | Extra-optimization improvement/% | Gradient runtime/h | Extra-optimization runtime/h |
|---|---:|---:|---:|---:|---:|
| Burgers $0.005/\pi$ | 101 | +2.32 | +43.56 | 5.62 | 5.24 |
| Burgers $0.005/\pi$ | 1009 | +46.13 | +77.36 | 5.78 | 5.48 |
| Burgers $0.005/\pi$ | 5003 | +11.47 | +34.69 | 5.82 | 5.20 |
| Burgers $0.02/\pi$ | 101 | -0.90 | +18.55 | 5.36 | 5.13 |
| Burgers $0.02/\pi$ | 1009 | -3.78 | +3.52 | 5.27 | 5.07 |
| Burgers $0.02/\pi$ | 5003 | -2.91 | +3.38 | 5.29 | 4.88 |
| Allen-Cahn | 101 | -3.13 | +13.83 | 7.94 | 8.20 |
| Allen-Cahn | 1009 | +0.49 | +3.48 | 8.32 | 8.33 |
| Allen-Cahn | 5003 | +0.40 | -5.03 | 8.09 | 7.60 |
| Allen-Cahn | 12007 | -0.86 | +1.40 | 8.03 | 7.70 |
| Allen-Cahn | 65537 | +0.03 | -6.38 | 7.72 | 7.88 |
| Heat | 101 | +2.84 | +3.25 | 6.00 | 5.58 |
| Heat | 1009 | -3.35 | -19.88 | 6.02 | 5.49 |
| Heat | 5003 | +0.69 | +0.55 | 5.87 | 5.37 |

&nbsp;&nbsp;Table S2 reports the Burgers phase-correction experiment. Location shifts are absolute values in spatial-coordinate units; total error is relative $L_2$. Phase correction and overall error reduction are related, but need not move together in every run.

**Table S2. Phase-correction results for Burgers, $t=0.5\to0.6$**

| Run ID | Original relative error | Corrected relative error | Error improvement/% | Original absolute shock shift | Corrected absolute shock shift |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.003287 | 0.003230 | +1.74 | 0.000047 | 0.000061 |
| 3407 | 0.013881 | 0.009657 | +30.43 | 0.000659 | 0.000415 |
| 10086 | 0.006104 | 0.003325 | +45.53 | 0.000284 | 0.000111 |
| 7 | 0.008916 | 0.007174 | +19.54 | 0.000336 | 0.000205 |
| 2024 | 0.038831 | 0.028223 | +27.32 | 0.002103 | 0.001463 |

&nbsp;&nbsp;Table S3 compares the maximum input-state spatial gradient $S_n=\max_x|\partial_x\hat u_n|$ and dimensionless indicator $C_n$ at intervals 2 and 3 for ten Burgers baseline runs at the reference viscosity. The two rules trigger at the first $S_n\ge50$ and $C_n\ge0.40$ crossings, respectively. Interval numbers match those in the main text. The first five runs were used to set the threshold; the other five checked its trigger interval. They are not ten independent replications of an intervention effect. For each trajectory, the largest $S_n$ and $C_n$ values over intervals 0–2 occur at interval 2, so the reported $S_2$ and $C_2$ also verify that no earlier interval crossed either threshold.

**Table S3. Run-wise comparison of first-trigger rules for Burgers at the reference viscosity**

| Random initialization ID | $S_2$ | $S_3$ | $C_2$ | $C_3$ | First trigger (S/C) |
|---:|---:|---:|---:|---:|---:|
| 42 | 22.88 | 79.15 | 0.181 | 0.629 | 3 / 3 |
| 3407 | 22.83 | 78.94 | 0.181 | 0.628 | 3 / 3 |
| 10086 | 22.56 | 79.43 | 0.179 | 0.632 | 3 / 3 |
| 7 | 22.85 | 78.10 | 0.181 | 0.621 | 3 / 3 |
| 2024 | 22.55 | 81.82 | 0.179 | 0.649 | 3 / 3 |
| 101 | 23.10 | 79.14 | 0.183 | 0.629 | 3 / 3 |
| 1009 | 22.48 | 78.83 | 0.178 | 0.627 | 3 / 3 |
| 5003 | 22.40 | 78.53 | 0.177 | 0.622 | 3 / 3 |
| 12007 | 22.74 | 78.95 | 0.180 | 0.626 | 3 / 3 |
| 65537 | 22.07 | 79.15 | 0.175 | 0.630 | 3 / 3 |

&nbsp;&nbsp;Table S4 gives training times for the two key-interval interventions in Table 5. Each time begins at the intervention interval and ends at $t=0.9$; common earlier training is excluded. Together with Table 5's area and endpoint errors, these values reproduce every pair in Figure 5.

**Table S4. Run-wise training times for two Burgers key-interval interventions**

| Run ID | Key-gradient runtime/h | Extra-optimization runtime/h |
|---:|---:|---:|
| 101 | 6.257 | 5.618 |
| 1009 | 5.658 | 5.674 |
| 5003 | 6.102 | 5.544 |
| 12007 | 6.177 | 5.652 |
| 65537 | 5.942 | 5.725 |

&nbsp;&nbsp;Tables S5 and S6 give run-wise results for the different initial condition and the residual-gradient components, respectively. Table S5 uses the $t=0.6$ to $0.9$ window; Table S6 uses the same evaluation window as the key-interval comparison.

**Table S5. Run-wise Burgers results under a different initial condition**

| Run ID | Trigger interval | Baseline endpoint | Gradient endpoint | Extra-training endpoint | Gradient area improvement/% | Extra-training area improvement/% | Gradient time/h | Extra-training time/h |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 4 | 0.003757 | 0.003893 | 0.003130 | -7.65 | 13.23 | 5.183 | 4.612 |
| 1009 | 4 | 0.003824 | 0.005575 | 0.003971 | -28.05 | -3.28 | 4.791 | 4.005 |
| 5003 | 4 | 0.004820 | 0.003011 | 0.003942 | 30.06 | 23.12 | 4.965 | 4.178 |
| 12007 | 4 | 0.004584 | 0.003836 | 0.003647 | 11.57 | 19.13 | 4.919 | 4.147 |
| 65537 | 4 | 0.003489 | 0.003606 | 0.002857 | -5.11 | 24.95 | 4.978 | 4.349 |

The absolute error areas for Table S5 are given below over the same $t=0.6$ to $0.9$ window. Together with the run-wise improvement rates, they reproduce the three means reported in Section 5.6.

**Table S5 (continued). Absolute post-intervention error areas under the different initial condition**

| Run ID | Baseline area | Gradient area | Extra-training area |
|---:|---:|---:|---:|
| 101 | 0.001014072 | 0.001091609 | 0.000879860 |
| 1009 | 0.001079031 | 0.001381705 | 0.001114403 |
| 5003 | 0.001236831 | 0.000865059 | 0.000950843 |
| 12007 | 0.001279061 | 0.001131029 | 0.001034319 |
| 65537 | 0.001112736 | 0.001169643 | 0.000835054 |

**Table S6. Run-wise comparison of residual-gradient components**

| Run ID | Baseline endpoint | All-residual endpoint | Stage-residual endpoint | Endpoint-residual endpoint | Extra-training endpoint | All-residual area | Stage-residual area | Endpoint-residual area | Extra-training area |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 0.012188 | 0.005491 | 0.005978 | 0.005882 | 0.004431 | 0.001638 | 0.001702 | 0.001784 | 0.001298 |
| 1009 | 0.024932 | 0.004051 | 0.003056 | 0.003648 | 0.008821 | 0.001261 | 0.001102 | 0.001310 | 0.002736 |
| 5003 | 0.006354 | 0.005630 | 0.006072 | 0.006087 | 0.004536 | 0.002205 | 0.002268 | 0.002186 | 0.001968 |
| 12007 | 0.019333 | 0.004201 | 0.003566 | 0.003260 | 0.003704 | 0.001535 | 0.001421 | 0.001320 | 0.001078 |
| 65537 | 0.011562 | 0.004300 | 0.003708 | 0.003582 | 0.002945 | 0.001471 | 0.001461 | 0.001669 | 0.001123 |

**Table S7. Eight single-interval gradient-intervention candidates in three preliminary runs**

Endpoint relative error at $t=0.9$:

| Run ID | Interval 0 | 1 | 2 | 3 (rule) | 4 | 5 | 6 | 7 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.003541 | 0.003550 | 0.004154 | **0.003376** | 0.004170 | 0.003959 | 0.003852 | 0.003548 |
| 3407 | 0.019545 | 0.016876 | 0.018957 | **0.004315** | 0.008267 | 0.011220 | 0.012668 | 0.015861 |
| 2024 | 0.101646 | 0.095454 | 0.131552 | **0.035095** | 0.111974 | 0.093430 | 0.090059 | 0.089459 |

Common-window error area from $t=0.2$ to $0.9$:

**Table S7 (continued). Common-window error areas for the eight intervention candidates**

| Run ID | Interval 0 | 1 | 2 | 3 (rule) | 4 | 5 | 6 | 7 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.002374 | 0.002340 | 0.002547 | **0.002274** | 0.002637 | 0.002496 | 0.002476 | 0.002476 |
| 3407 | 0.008950 | 0.007608 | 0.008080 | **0.002958** | 0.005268 | 0.006495 | 0.007000 | 0.007371 |
| 2024 | 0.027247 | 0.026496 | 0.033980 | **0.014584** | 0.029072 | 0.025369 | 0.025108 | 0.025494 |

&nbsp;&nbsp;In Table S7, interval 3 gives the lowest endpoint error and common-window area in all three runs. Because these runs informed the selection rule, their ranking is not counted as an independent intervention-effect result.

&nbsp;&nbsp;Table S8 summarizes nine observations from three Burgers trajectories and three intervals used in Section 5.9. Define $M_{\eta}=\|\eta_n\|$, $M_{\rm state}=M_{\eta}+\bar L_{u,n}\|e_n\|$, and $M_{\rm total}=M_{\rm state}+P_n$. Here $\bar L_{u,n}$ is the mean finite-direction state-response ratio, and $P_n$ is the mean output response to three parameter-perturbation directions at relative scale $10^{-4}$. These are exploratory scores, not neighborhood constants from Eq. (2) or an additive error theorem. Coverage counts cases where a score is at least the observed next-step error.

**Table S8. Summary of nine local empirical scores against observed next-step error**

| Score | Spearman correlation | Mean absolute error | Cases covered | Median score / observed error |
|---|---:|---:|---:|---:|
| $M_{\eta}$ | 0.917 | 0.00330 | 2/9 | 0.733 |
| $M_{\rm state}$ | 0.850 | 0.00718 | 7/9 | 2.013 |
| $M_{\rm total}$ | 0.783 | 0.00757 | 8/9 | 2.031 |

The nine relative $L_2$ values used to recompute the correlations, coverage rates, and median ratios are below. $M_{\rm state}$ uses state-response ratios rounded to three decimals, so its last digits may differ slightly from calculations using unrounded ratios.

**Table S8 (continued). Nine observations used to compute the empirical scores**

| Seed | Interval | Observed next-step error | $M_{\eta}$ | $M_{\rm state}$ | $M_{\rm total}$ |
|---:|---:|---:|---:|---:|---:|
| 42 | 2 | 0.003754068 | 0.002753013 | 0.013614915 | 0.014389274 |
| 42 | 3 | 0.002967930 | 0.002653431 | 0.007976700 | 0.008536924 |
| 42 | 4 | 0.003286712 | 0.002058387 | 0.005275623 | 0.005806626 |
| 3407 | 2 | 0.004469413 | 0.003095893 | 0.014062104 | 0.014548650 |
| 3407 | 3 | 0.010115357 | 0.009159048 | 0.017047562 | 0.017633329 |
| 3407 | 4 | 0.013880774 | 0.007352354 | 0.013755374 | 0.014057935 |
| 2024 | 2 | 0.009272005 | 0.011522995 | 0.020092004 | 0.020590765 |
| 2024 | 3 | 0.019488251 | 0.022257238 | 0.039225007 | 0.039581973 |
| 2024 | 4 | 0.038830918 | 0.025576540 | 0.038302368 | 0.038638794 |

&nbsp;&nbsp;The nine observations combine intervals 2, 3, and 4 from three trajectories; intervals from the same trajectory are not independent runs. Higher coverage for $M_{\rm total}$ comes with overestimation and weaker ranking correlation, so it is not a validated error bound.

&nbsp;&nbsp;Relative error follows Section 4.4 and area is integrated by the trapezoidal rule over the stated window. Improvement is computed within each paired baseline and intervention run before aggregation. Table 10 and Figure 7 use the full $t=0.2$ to $0.9$ rollout window, while Tables 4 and 5 use the post-intervention $t=0.6$ to $0.9$ window. Baseline and intervention predictions agree before intervention. Reference states enter mechanism diagnosis and post-training evaluation, not future training labels.
