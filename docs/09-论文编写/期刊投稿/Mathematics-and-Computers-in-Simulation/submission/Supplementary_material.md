# Supplementary results for SR-PINN-RK error propagation

Table S1 reports run-wise area improvements and post-intervention training times for the two new Burgers viscosities, Allen-Cahn, and heat. Positive values indicate lower error relative to the paired baseline. Training time starts at the intervention interval. Evaluation windows are specified in Section 4.4; absolute areas are not pooled across equations.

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

Table S2 reports the Burgers phase-correction experiment. Location shifts are absolute values in spatial-coordinate units; total error is relative $L_2$. Phase correction and overall error reduction are related, but need not move together in every run.

**Table S2. Phase-correction results for Burgers, $t=0.5\to0.6$**

| Run ID | Original relative error | Corrected relative error | Error improvement/% | Original absolute shock shift | Corrected absolute shock shift |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.003287 | 0.003230 | +1.74 | 0.000047 | 0.000061 |
| 3407 | 0.013881 | 0.009657 | +30.43 | 0.000659 | 0.000415 |
| 10086 | 0.006104 | 0.003325 | +45.53 | 0.000284 | 0.000111 |
| 7 | 0.008916 | 0.007174 | +19.54 | 0.000336 | 0.000205 |
| 2024 | 0.038831 | 0.028223 | +27.32 | 0.002103 | 0.001463 |

Table S3 compares the maximum input-state spatial gradient $S_n=\max_x|\partial_x\hat u_n|$ and dimensionless indicator $C_n$ at intervals 2 and 3 for ten Burgers baseline runs at the reference viscosity. The two rules trigger at the first $S_n\ge50$ and $C_n\ge0.40$ crossings, respectively. Interval numbers match those in the main text. The first five runs were used to set the threshold; the other five checked its trigger interval. They are not ten independent replications of an intervention effect. For each trajectory, the largest $S_n$ and $C_n$ values over intervals 0–2 occur at interval 2, so the reported $S_2$ and $C_2$ also verify that no earlier interval crossed either threshold.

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

**Table S3b. First crossings for both rules by case. The nominal rows repeat the last five runs above. Both rules agree in every row.**

| Case | Seed | Interval | Prior max S | S at trigger | Prior max C | C at trigger |
| --- | --- | --- | --- | --- | --- | --- |
| nominal | 101 | 3 | 23.10054 | 79.13798 | 0.18297 | 0.62902 |
| nominal | 1009 | 3 | 22.47930 | 78.83049 | 0.17838 | 0.62735 |
| nominal | 5003 | 3 | 22.40249 | 78.53316 | 0.17750 | 0.62166 |
| nominal | 12007 | 3 | 22.74253 | 78.94835 | 0.17998 | 0.62646 |
| nominal | 65537 | 3 | 22.06948 | 79.14970 | 0.17539 | 0.62955 |
| low | 101 | 3 | 27.12650 | 105.34905 | 0.21396 | 0.83462 |
| low | 1009 | 3 | 26.14678 | 105.46059 | 0.20629 | 0.83783 |
| low | 5003 | 3 | 26.26975 | 106.66404 | 0.20718 | 0.83991 |
| high | 101 | 4 | 47.72240 | 60.99246 | 0.38466 | 0.49608 |
| high | 1009 | 4 | 46.99406 | 60.86397 | 0.37983 | 0.49420 |
| high | 5003 | 4 | 47.24703 | 61.10197 | 0.38154 | 0.49771 |
| ic08 | 101 | 4 | 23.35334 | 54.69312 | 0.23181 | 0.54287 |
| ic08 | 1009 | 4 | 22.65511 | 54.97100 | 0.22515 | 0.54808 |
| ic08 | 5003 | 4 | 21.95998 | 55.17442 | 0.21861 | 0.55135 |
| ic08 | 12007 | 4 | 22.51055 | 54.54090 | 0.22448 | 0.54471 |
| ic08 | 65537 | 4 | 22.59438 | 55.90693 | 0.22483 | 0.55577 |

Table S4 gives training times for the two key-interval interventions in Table 8. Each time begins at the intervention interval and ends at $t=0.9$; common earlier training is excluded. Together with Table 8's area and endpoint errors, these values reproduce every pair in Figure 8.

**Table S4. Run-wise training times for two Burgers key-interval interventions**

| Run ID | Key-gradient runtime/h | Extra-optimization runtime/h |
|---:|---:|---:|
| 101 | 6.257 | 5.618 |
| 1009 | 5.658 | 5.674 |
| 5003 | 6.102 | 5.544 |
| 12007 | 6.177 | 5.652 |
| 65537 | 5.942 | 5.725 |

Tables S5 and S6 give run-wise results for the different initial condition and the residual-gradient components, respectively. Table S5 uses the $t=0.6$ to $0.9$ window; Table S6 includes the intervention exit and integrates from $t=0.5$ to $0.9$.

**Table S5. Run-wise Burgers results under a different initial condition**

| Run ID | Trigger interval | Baseline endpoint | Gradient endpoint | Extra-training endpoint | Gradient area improvement/% | Extra-training area improvement/% | Gradient time/h | Extra-training time/h |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 4 | 0.003757 | 0.003893 | 0.003130 | -7.65 | 13.23 | 5.183 | 4.612 |
| 1009 | 4 | 0.003824 | 0.005575 | 0.003971 | -28.05 | -3.28 | 4.791 | 4.005 |
| 5003 | 4 | 0.004820 | 0.003011 | 0.003942 | 30.06 | 23.12 | 4.965 | 4.178 |
| 12007 | 4 | 0.004584 | 0.003836 | 0.003647 | 11.57 | 19.13 | 4.919 | 4.147 |
| 65537 | 4 | 0.003489 | 0.003606 | 0.002857 | -5.11 | 24.95 | 4.978 | 4.349 |

The absolute error areas for Table S5 are given below over the same $t=0.6$ to $0.9$ window. The extra-training column also appears in Table S9 after rescaling.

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

In Table S7, interval 3 gives the lowest endpoint error and common-window area in all three runs. Because these runs informed the selection rule, their ranking is not counted as an independent intervention-effect result.

Table S8 summarizes nine observations from three Burgers trajectories and three intervals used in the exploratory analysis. Define $M_{\eta}=\|\eta_n\|$, $M_{\rm state}=M_{\eta}+\bar L_{u,n}\|e_n\|$, and $M_{\rm total}=M_{\rm state}+P_n$. Here $\bar L_{u,n}$ is the mean finite-direction state-response ratio, and $P_n$ is the mean output response to three parameter-perturbation directions at relative scale $10^{-4}$. These are exploratory scores, not neighborhood constants from Eq. (2) or an additive error theorem. Coverage counts cases where a score is at least the observed next-step error.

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

The nine observations combine intervals 2, 3, and 4 from three trajectories; intervals from the same trajectory are not independent runs. Higher coverage for $M_{\rm total}$ comes with overestimation and weaker ranking correlation, so it is not a validated error bound.

**Table S9. Changed amplitude. Areas and paired differences, all scaled by $10^6$.**

| Seed | $A_0$ | $A_3$ | $A_4$ | $D$ | $B$ |
| --- | --- | --- | --- | --- | --- |
| 101 | 1014.07 | 1009.34 | 879.86 | 129.48 | 134.21 |
| 1009 | 1079.03 | 838.67 | 1114.40 | -275.74 | -35.37 |
| 5003 | 1236.83 | 1315.08 | 950.84 | 364.24 | 285.99 |
| 12007 | 1279.06 | 1428.45 | 1034.32 | 394.13 | 244.74 |
| 65537 | 1112.74 | 1080.83 | 835.05 | 245.78 | 277.68 |

**Table S9 (continued). Changed amplitude. Endpoint errors and percentage reductions in area from baseline.**

| Seed | Baseline end | Fixed end | Delayed end | Fixed (%) | Delayed (%) |
| --- | --- | --- | --- | --- | --- |
| 101 | 0.003757 | 0.003680 | 0.003130 | 0.47 | 13.23 |
| 1009 | 0.003824 | 0.002741 | 0.003971 | 22.28 | -3.28 |
| 5003 | 0.004820 | 0.005628 | 0.003942 | -6.33 | 23.12 |
| 12007 | 0.004584 | 0.005148 | 0.003647 | -11.68 | 19.13 |
| 65537 | 0.003489 | 0.003599 | 0.002857 | 2.87 | 24.95 |

**Table S10. Higher viscosity. Areas and paired differences, all scaled by $10^6$.**

| Seed | $A_0$ | $A_3$ | $A_4$ | $D$ | $B$ |
| --- | --- | --- | --- | --- | --- |
| 101 | 689.95 | 684.86 | 561.95 | 122.91 | 128.00 |
| 1009 | 706.91 | 679.98 | 682.00 | -2.02 | 24.90 |
| 5003 | 1333.45 | 1140.82 | 1288.40 | -147.58 | 45.05 |

**Table S10 (continued). Higher viscosity. Endpoint errors and percentage reductions in area from baseline.**

| Seed | Baseline end | Fixed end | Delayed end | Fixed (%) | Delayed (%) |
| --- | --- | --- | --- | --- | --- |
| 101 | 0.002836 | 0.002825 | 0.002336 | 0.74 | 18.55 |
| 1009 | 0.002670 | 0.002465 | 0.002406 | 3.81 | 3.52 |
| 5003 | 0.004998 | 0.004021 | 0.004989 | 14.45 | 3.38 |

Areas use $[0.6,0.9]$. In the scaled units above, median $D$ was 245.78 and −2.02, and median $B$ was 244.74 and 45.05, respectively. Both were positive in 4/5 and 1/3 pairs.

**Table S11. Formal runs. Both errors and the response use the exit reference norm.**

| Seed | Step | Original | Replaced | Response | $10^6 K$ | Cosine | $10^6 G$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 2 | 0.002557 | 0.001877 | 0.001328 | 1.254 | 0.251 | 3.017 |
| 101 | 3 | 0.007862 | 0.004663 | 0.003813 | 25.525 | 0.718 | 40.068 |
| 101 | 4 | 0.010486 | 0.004773 | 0.006176 | 49.019 | 0.831 | 87.165 |
| 1009 | 2 | 0.004252 | 0.003670 | 0.003069 | -4.806 | -0.213 | 4.613 |
| 1009 | 3 | 0.011802 | 0.010977 | 0.001661 | 16.034 | 0.440 | 18.793 |
| 1009 | 4 | 0.018966 | 0.010255 | 0.009124 | 171.322 | 0.916 | 254.563 |
| 5003 | 2 | 0.005345 | 0.003673 | 0.003341 | 3.917 | 0.160 | 15.081 |
| 5003 | 3 | 0.005129 | 0.003273 | 0.003540 | 3.067 | 0.132 | 15.596 |
| 5003 | 4 | 0.005666 | 0.001872 | 0.004556 | 7.842 | 0.460 | 28.595 |
| 12007 | 2 | 0.003049 | 0.003586 | 0.002231 | -8.542 | -0.534 | -3.564 |
| 12007 | 3 | 0.009679 | 0.002667 | 0.007856 | 24.860 | 0.593 | 86.569 |
| 12007 | 4 | 0.013332 | 0.003917 | 0.009635 | 69.562 | 0.922 | 162.403 |
| 65537 | 2 | 0.004269 | 0.003441 | 0.004263 | -11.794 | -0.402 | 6.383 |
| 65537 | 3 | 0.006071 | 0.004406 | 0.002474 | 11.329 | 0.520 | 17.449 |
| 65537 | 4 | 0.008421 | 0.002950 | 0.005913 | 27.248 | 0.781 | 62.209 |

**Table S11b. Development runs. Both errors and the response use the exit reference norm.**

| Seed | Step | Original | Replaced | Response | $10^6 K$ | Cosine | $10^6 G$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 2 | 0.003754 | 0.002753 | 0.003585 | -6.337 | -0.321 | 6.514 |
| 42 | 3 | 0.002968 | 0.002653 | 0.001844 | -1.634 | -0.167 | 1.768 |
| 42 | 4 | 0.003287 | 0.002058 | 0.001885 | 3.013 | 0.388 | 6.566 |
| 3407 | 2 | 0.004469 | 0.003096 | 0.003311 | -0.574 | -0.028 | 10.391 |
| 3407 | 3 | 0.010115 | 0.009159 | 0.003246 | 7.893 | 0.133 | 18.432 |
| 3407 | 4 | 0.013881 | 0.007352 | 0.007542 | 81.732 | 0.737 | 138.619 |
| 2024 | 2 | 0.009272 | 0.011523 | 0.002872 | -55.056 | -0.832 | -46.809 |
| 2024 | 3 | 0.019488 | 0.022257 | 0.003141 | -125.461 | -0.897 | -115.593 |
| 2024 | 4 | 0.038831 | 0.025577 | 0.013497 | 671.502 | 0.973 | 853.681 |

Seven of nine development comparisons improved. Seed 2024 had negative $G$ in intervals 2 and 3. Intervals share trajectories and cohorts are reported separately.

## Supplementary analyses and comparisons

![Figure S1](figures/Figure_S1.png)

Figure S1. Mean errors across equations on logarithmic scales.

Constraints on all residuals, stage residuals only, and the endpoint residual only involved 51, 50, and 1 gradient components, respectively. Their loss terms were scaled by $1$, $51/50$, and $51$ to reduce scale differences arising from component count. All five runs used matched interval starting conditions and the same other training settings.

Mean endpoint errors for the three constraints were $4.735\times10^{-3}$, $4.476\times10^{-3}$, and $4.492\times10^{-3}$; mean common-window areas were $1.622\times10^{-3}$, $1.591\times10^{-3}$, and $1.654\times10^{-3}$. All three reduced endpoint error in all five runs, but the stage-only constraint had the lowest mean endpoint error, while the endpoint-only constraint had a slightly larger mean area than the complete constraint. Mean training times were 6.03 h, 5.77 h, and 5.69 h. Constraining all residuals took the most time and showed no stable advantage.

We use the public dtPINN implementation [10] for the same Burgers and Allen-Cahn tasks from $t=0.1$ to $t=0.9$. Within that framework, we compare sequential eight-interval training with one network covering the full time domain in three paired runs. The eight-interval group allocates 8,000 residual points across its intervals; the full-domain group uses the same total number of residual points. Both begin with Adam and then use subsequent L-BFGS rounds according to their loss thresholds.

The adaptation changes the authors' starting time, boundary inputs, and sampling implementation. It is not a line-by-line reproduction of the published numerical results. The sequential branches have 62,816/70,816 parameters for Burgers/Allen-Cahn, while full-domain branches have 7,852/8,852 and SR-PINN-RK has 7,750. dtPINN fits the initial state through a soft loss, whereas SR-PINN-RK starts from a known state. Cross-architecture results therefore provide a same-task accuracy and cost comparison, not an equal-parameter ablation.

The ranking of the two dtPINN modes reverses across equations. Full-domain training gives lower area and endpoint error than eight-interval training in all three Burgers runs; eight-interval training is more accurate in all three Allen-Cahn runs. Whether temporal decomposition helps depends on the equation and its implementation.

![Figure S2](figures/Figure_S2.png)

Figure S2. Time courses of dtPINN and SR-PINN-RK errors.

**Table S12. Endpoint errors and full-window dtPINN areas.**

| Equation | Seed | SR end | Seq. end | Full end | Seq. area | Full area |
| --- | --- | --- | --- | --- | --- | --- |
| Burgers | 101 | 0.01219 | 0.19609 | 0.01934 | 0.07005 | 0.00783 |
| Burgers | 1009 | 0.02493 | 0.04665 | 0.00554 | 0.01011 | 0.00342 |
| Burgers | 5003 | 0.00635 | 0.08658 | 0.02719 | 0.02818 | 0.01053 |
| Allen-Cahn | 101 | 0.00401 | 0.03216 | 0.61606 | 0.01136 | 0.28073 |
| Allen-Cahn | 1009 | 0.01805 | 0.03799 | 0.62877 | 0.01565 | 0.28075 |
| Allen-Cahn | 5003 | 0.01592 | 0.03219 | 0.07444 | 0.01053 | 0.02644 |

Table S12 integrates area from $t=0.2$ to $0.9$, so its values cannot be directly compared with the post-intervention areas in Tables 6 and 8. The sequential group has higher endpoint error than the paired SR-PINN-RK baseline in all six runs; one full-domain Burgers run does better. Mean training times are about 45.7 s for Burgers and 48.0 s for Allen-Cahn with sequential training, versus 91.0 s and 53.7 s with full-domain training. Network size, treatment of the initial state, temporal discretization, and hardware differ from SR-PINN-RK, preventing a general speed or accuracy ranking.

Across nine observations from three Burgers runs and three intervals, $\|\eta_n\|$ correlates with next-step true error at Spearman 0.917. It is computed by retraining from the reference input state with inherited weights, so it ranks the observed cases well but cannot be used for interval selection during rollout.

![Figure S3](figures/Figure_S3.png)

Figure S3. Mixed interval error and next-step error on three development trajectories.

We also add mixed interval error, finite-direction input-state response, and parameter-perturbation response to form the exploratory score $M_{\rm total}$ (defined before Supplementary Table S8). The score is at least the observed error in eight of nine cases, but its median estimate is about 2.03 times the true error. Because $\eta_n$ already reflects the inherited-weight path, adding a parameter response may count part of that effect twice. This score is not an error bound, and its Burgers correlation does not extend to Allen-Cahn or heat.

The nine observations come from three continuous trajectories, not nine independent runs. Their ordering correlation motivates further study of mixed interval error, but neither verifies the neighborhood condition in Eq. (2) nor supplies a quantity available during actual propagation. Key-interval responses also vary substantially by direction; finite perturbations cannot establish a global Lipschitz constant.

**Table S13. Reductions in summed squared error at the endpoint. The central share uses totals over five trajectories.**

| Treatment | Central | Middle | Far | Total | Central share |
| --- | --- | --- | --- | --- | --- |
| Gradient | 0.06353459 | 0.00041560 | 0.00019493 | 0.06414512 | 99.05% |
| Extra Adam | 0.06056518 | 0.00054490 | 0.00164857 | 0.06275865 | 96.50% |

## Data sources

Tables S3b, S9–S10 and S11 use trigger.csv, timing.csv and response.csv, respectively. The file space.csv records regional reductions in summed squared error and zero-crossing displacement. The script evidence.py computes the measurements and figures from baseline and branch predictions.
