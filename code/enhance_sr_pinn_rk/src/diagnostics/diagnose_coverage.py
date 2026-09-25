"""诊断 D：定位约束来源——「点覆盖」还是「优化预算」？

问题
----
RAR 的作用机制是「在残差大的地方补点」。这个机制只有在
**训练点之间存在盲区**（点与点之间的残差显著大于点上的残差）时才有着力点。
若残差在域内是均匀的，则 250 个点已经代表了整个残差场，
再按残差加点只是在把优化器已经知道的信息重复一遍。

方法
----
取每个区间末保存的模型（`checkpoints/interval_NN_end.weights.h5`），
在三个点集上计算 RK 各 stage 残差的 RMS 均值：

  1. 训练用的 250 点（由 `select_training_indices` 精确重建）
  2. 参考网格全部 256 点
  3. 域内均匀 4097 点稠密网格

判定
----
  * 稠密/训练 ≈ 1  -> 残差均匀，**瓶颈是优化预算/模型容量，不是点覆盖**
                      => RAR（改点集）空间很小
  * 稠密/训练 >> 1 -> 点之间有盲区，**点覆盖是瓶颈**
                      => RAR 有明确空间

结果（2026-09-23，baseline seed 42）
-----------------------------------
  稠密/训练 比值均值 = **1.16x**，其中区间 0-2 为 0.99-1.00x、区间 3-7 为 1.21-1.32x。
  => 残差在域内基本均匀，**点覆盖不是瓶颈**。

用法
----
    python code/enhance_sr_pinn_rk/src/diagnostics/diagnose_coverage.py
    约 2 分钟，不启动训练。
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
N_DENSE = 4097


def main() -> None:
    import tensorflow as tf

    from src.data.problems import get_problem
    from src.experiments.run_enhanced_sr_train import (
        compute_residual_stack,
        select_training_indices,
    )
    from src.models.mlp import build_mlp_from_config
    from src.models.rk import RKNetwork
    from src.utils.io import load_yaml

    print("=" * 78)
    print("诊断 D：约束来源——点覆盖 vs 优化预算")
    print("=" * 78)

    cfg = load_yaml(RUN / "config.resolved.json")
    x = np.load(RUN / "x_grid.npy").reshape(-1)
    ref = np.load(RUN / "reference.npy")
    pred = np.load(RUN / "prediction.npy")
    dt = float(cfg["train"]["delta_t"])
    x_lo, x_hi = float(x.min()), float(x.max())
    train_idx = select_training_indices(cfg, x)
    x_dense = np.linspace(x_lo, x_hi, N_DENSE)

    def residual_rms(model, xs: np.ndarray, u_start: np.ndarray) -> np.ndarray:
        """在网格 xs 上算各 RK stage 残差 RMS；u_start 按需插值到 xs。"""
        u0 = u_start if u_start.size == xs.size else np.interp(xs, x, u_start)
        dtype = model.dtype
        batch = {
            "x": tf.constant(xs.reshape(-1, 1), dtype=dtype),
            "u_start": tf.constant(u0.reshape(-1, 1), dtype=dtype),
            "dt": tf.constant(np.full((xs.size, 1), dt), dtype=dtype),
            "x_left": tf.constant([[x_lo]], dtype=dtype),
            "x_right": tf.constant([[x_hi]], dtype=dtype),
        }
        stack = compute_residual_stack(model, batch).numpy()
        return np.sqrt(np.mean(stack**2, axis=1))

    print(f"\n训练点 {train_idx.size} 个 / 参考网格 {x.size} 点 / 稠密网格 {N_DENSE} 点\n")
    print(f"{'区间':>4} {'训练250点':>12} {'网格256点':>12} {'稠密4097点':>12} {'稠密/训练':>10} {'真实误差':>12}")
    ratios = []
    for interval in range(int(cfg["train"]["interval_count"])):
        weights = RUN / "checkpoints" / f"interval_{interval:02d}_end.weights.h5"
        if not weights.exists():
            continue
        problem = get_problem(str(cfg["equation"]["name"]))
        network = build_mlp_from_config(cfg)
        model = RKNetwork(
            network,
            problem,
            stages=int(cfg["model"]["rk_stages"]),
            dtype=str(cfg["model"]["dtype"]),
        )
        _ = model(tf.constant(np.zeros((1, 1), dtype=np.float32)))
        model.load_weights(str(weights))

        on_train = residual_rms(model, x[train_idx], ref[interval]).mean()
        on_grid = residual_rms(model, x, ref[interval]).mean()
        on_dense = residual_rms(model, x_dense, ref[interval]).mean()
        err = float(
            np.linalg.norm(pred[interval + 1] - ref[interval + 1])
            / np.linalg.norm(ref[interval + 1])
        )
        ratios.append(on_dense / on_train)
        print(
            f"{interval:>4} {on_train:>12.4e} {on_grid:>12.4e} {on_dense:>12.4e} "
            f"{on_dense / on_train:>9.2f}x {err:>12.4e}"
        )

    mean_ratio = float(np.mean(ratios))
    print(f"\n  稠密/训练 残差比 均值 = {mean_ratio:.2f}x")
    if mean_ratio < 1.5:
        print("  判定：❌ 残差在域内基本均匀 -> 点覆盖不是瓶颈 -> RAR（改点集）空间很小")
    else:
        print("  判定：✅ 点之间存在显著盲区 -> 点覆盖是瓶颈 -> RAR 有明确空间")


if __name__ == "__main__":
    main()
