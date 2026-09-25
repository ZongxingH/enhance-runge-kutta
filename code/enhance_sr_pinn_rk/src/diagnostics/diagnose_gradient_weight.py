"""诊断 E：梯度增强项的权重口径与量级（对齐 gPINN）。

背景
----
gPINN 原文（§2.2）两个损失**同口径**：

    L = wf·Lf + wb·Lb + Σᵢ wgi·Lgi,   Lf = mean(f²),   Lgi = mean((∂f/∂xᵢ)²)
    本研究中 wf = wb = 1

本项目修正前的实现是**口径不一致**的：

    sse_n = reduce_sum(residual²)        基础损失：求和
    sse_g = reduce_mean(residual_x²)     梯度损失：求均值
    total = sse_n + sse_b + weight · sse_g

→ weight 与 wgi 相差 N·C 倍（250×51 = 12750），超参无量纲可解释性。

**2026-09-23 已修正**：`sse_g` 改为 `reduce_sum`，于是

    total = N·C · [mean(r²) + weight · mean((∂r/∂x)²)]     ⇒  weight ≡ wgi

基础损失未动，故 5 个基线 + C250 仍然有效。

本脚本实测
----------
  1. 修正后 weight 是否严格等价于 wgi；
  2. 梯度项在真实总损失中的占比；
  3. **G/N 比值在训练过程中的漂移**——这决定"固定 weight"是否可行。

用法
----
    python code/enhance_sr_pinn_rk/src/diagnostics/diagnose_gradient_weight.py
    约 1 分钟，不启动训练。

实测结果（2026-09-23）
--------------------
    N·C = 12750；修正后 weight ≡ wgi（实测 gradient_loss/sse_g = 1.000000e-03）

    | 状态             | sse_n     | sse_g     | G/N       |
    |------------------|-----------|-----------|-----------|
    | 初始化（未训练） | 6.2853e+03| 3.9016e+02| 6.208e-02 |
    | 区间 0 训练末    | 4.6435e-03| 6.7924e+04| 1.463e+07 |

    **G/N 漂移 2.36e8 倍。**

结论
----
基础残差在训练中被压低约 1.4e6 倍，而残差的空间梯度反而增大 174 倍
（残差从"大而平滑"变成"小而粗糙"）。因此：

  * **固定 weight 无法维持固定占比**：weight=1 在初始化时只占 6%，在收敛后占 ~100%。
  * gPINN 的 `wgi ∈ {1, 0.1, 0.01}` **不可直接搬用**——那只在 G/N 保持 O(1) 时成立。
  * 对齐 gPINN 的权重必须走**相对归一化**（代码已支持但从未使用的
    `normalize: ratio_to_sse_n`，它令 gradient_loss = alpha · sse_n，即固定占比）。

参考值：若要让梯度项在区间 0 训练末占指定比例，对应 weight 为
    50% → 6.84e-08 ; 10% → 7.60e-09 ; 1% → 6.91e-10
（但这些值在初始化时几乎不起作用——正说明固定 weight 不可行。）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
COMMON_SRC = REPO_ROOT / "code" / "common_tf"
if str(COMMON_SRC) not in sys.path:
    sys.path.insert(0, str(COMMON_SRC))

RUN = REPO_ROOT / "code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_baseline"
CHECKPOINT = "interval_00_end.weights.h5"

# 与 B250 实跑配置一致，但 weight 显式取 1.0 以便直接读出 G/N
GRADIENT_CFG = {
    "enabled": True,
    "method": "finite_difference",
    "epsilon": 1.0e-3,
    "target": "all_residuals",
    "weighting": "none",
    "normalize": "none",
    "weight": 1.0,
    "microbatch_size": 0,
    "apply_to_lbfgs": False,
}
LEGACY_WEIGHT = 1.0e-3  # 旧配置取值，用于展示其在新口径下的占比


def main() -> None:
    import tensorflow as tf

    from src.data.problems import get_problem
    from src.experiments.run_enhanced_sr_train import compute_loss_terms, select_training_indices
    from src.models.mlp import build_mlp_from_config
    from src.models.rk import RKNetwork
    from src.utils.io import load_yaml

    print("=" * 78)
    print("诊断 E：梯度增强项的权重口径与量级（对齐 gPINN）")
    print("=" * 78)

    cfg = load_yaml(RUN / "config.resolved.json")
    x = np.load(RUN / "x_grid.npy").reshape(-1)
    ref = np.load(RUN / "reference.npy")
    dt = float(cfg["train"]["delta_t"])
    idx = select_training_indices(cfg, x)
    xv = x[idx]

    batch = {
        "x": tf.constant(xv.reshape(-1, 1), dtype="float32"),
        "u_start": tf.constant(ref[0][idx].reshape(-1, 1), dtype="float32"),
        "dt": tf.constant(np.full((xv.size, 1), dt), dtype="float32"),
        "x_left": tf.constant([[float(x.min())]], dtype="float32"),
        "x_right": tf.constant([[float(x.max())]], dtype="float32"),
    }

    def make_model() -> RKNetwork:
        tf.random.set_seed(42)
        np.random.seed(42)
        problem = get_problem(str(cfg["equation"]["name"]))
        network = build_mlp_from_config(cfg)
        model = RKNetwork(
            network, problem, stages=int(cfg["model"]["rk_stages"]), dtype=str(cfg["model"]["dtype"])
        )
        _ = model(tf.constant(np.zeros((1, 1), dtype=np.float32)))
        return model

    trained = make_model()
    trained.load_weights(str(RUN / "checkpoints" / CHECKPOINT))
    initial = make_model()  # Glorot 随机初始化，未训练

    def measure(model) -> tuple[float, float]:
        terms = compute_loss_terms(model, "viscous_burgers_1d", batch, {"gradient": GRADIENT_CFG})
        return float(terms["sse_n"].numpy()), float(terms["sse_g"].numpy())

    n_ini, g_ini = measure(initial)
    n_end, g_end = measure(trained)

    n_terms = xv.size * int(cfg["model"]["out_dim"])
    print(f"\n检查点 : checkpoints/{CHECKPOINT}     N·C = {n_terms}")

    print(f"\n{'状态':<24}{'sse_n':>14}{'sse_g':>14}{'G/N':>13}")
    print(f"{'初始化（未训练）':<22}{n_ini:>14.4e}{g_ini:>14.4e}{g_ini / n_ini:>13.3e}")
    print(f"{'区间 0 训练末':<24}{n_end:>14.4e}{g_end:>14.4e}{g_end / n_end:>13.3e}")

    drift = (g_end / n_end) / (g_ini / n_ini)
    print(f"\n  G/N 漂移 = {drift:.3e} 倍")
    print(f"  sse_n 变化 = {n_end / n_ini:.3e} 倍（残差被压低）")
    print(f"  sse_g 变化 = {g_end / g_ini:.3e} 倍（残差梯度反而增大）")

    print(f"\n--- 口径校验：weight 是否严格等价于 gPINN 的 wgi ---")
    w = 1.0e-3
    cfg_w = {**GRADIENT_CFG, "weight": w}
    terms = compute_loss_terms(trained, "viscous_burgers_1d", batch, {"gradient": cfg_w})
    sse_g_w = float(terms["sse_g"].numpy())
    glow = float(terms["sse_g_loss"].numpy())
    ratio = glow / sse_g_w
    print(f"  gradient_loss / sse_g = {ratio:.6e}   （应等于 weight = {w:.6e}）")
    # float32 下用相对容差；1e-12 的绝对容差在该量级下必然失败
    ok = abs(ratio - w) / w < 1.0e-5
    print(f"  等价性：{'✅ 成立（相对误差 %.2e）' % (abs(ratio - w) / w) if ok else '❌ 不成立'}")

    print(f"\n--- 固定 weight 的可行性（占区间 0 训练末总损失的比例）---")
    print(f"  旧配置 weight={LEGACY_WEIGHT:g} 在新口径下占 {LEGACY_WEIGHT * g_end / (n_end + LEGACY_WEIGHT * g_end):.2%}")
    for share in (0.5, 0.1, 0.01):
        w_need = share * n_end / ((1 - share) * g_end)
        share_ini = w_need * g_ini / (n_ini + w_need * g_ini)
        print(f"  目标占比 {share:>5.0%} -> weight={w_need:.3e}，但初始化时只占 {share_ini:.2e}")

    print(
        "\n  结论：G/N 在训练中漂移 2.4e8 倍，**固定 weight 无法维持固定占比**。\n"
        "        gPINN 的 wgi∈{1,0.1,0.01} 不可直接搬用；对齐必须走相对归一化\n"
        "        （代码已支持但未使用的 normalize: ratio_to_sse_n，令 gradient_loss = alpha·sse_n）。"
    )


if __name__ == "__main__":
    main()
