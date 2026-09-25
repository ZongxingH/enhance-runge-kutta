"""RAR 诊断脚本：验证「按残差选点」的前提是否成立。

用途
----
在投入更多机时之前，用已有产物回答三个问题：

  A. 残差评分与真实误差的相关性（残差高 = 误差大？）
  B. 教师误差在区间内被放大/衰减多少倍（误差传播特性）
  C. 残差阈值触发是否有信号（能否用残差水平替代固定步数）

数据来源
--------
  code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_c250/
    - model 权重（每区间末）、prediction.npy、reference.npy、x_grid.npy
    - train_history.jsonl 的 16 次 RAR 事件
  以及 5 个 seed 的 unified_baseline 产物（用于 B 的跨 seed 对照）

用法
----
    python code/enhance_sr_pinn_rk/src/diagnostics/diagnose_rar.py

不启动训练，约 1-2 分钟。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
COMMON_SRC = REPO_ROOT / "code" / "common_tf"
if str(COMMON_SRC) not in sys.path:
    sys.path.insert(0, str(COMMON_SRC))

from src.data.problems import get_problem  # noqa: E402
from src.models.mlp import build_mlp_from_config  # noqa: E402
from src.models.rk import RKNetwork  # noqa: E402
from src.utils.io import load_yaml  # noqa: E402

RUNS = {
    "c250": REPO_ROOT / "code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_c250",
    "baseline_42": REPO_ROOT
    / "code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_baseline",
}
BASELINE_SEEDS = (42, 3407, 10086, 7, 2024)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman 秩相关，不依赖 scipy。"""
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def load_interval_model(run_dir: Path, interval: int, config: dict):
    """恢复第 interval 个区间结束时的模型（用于计算该时刻的残差）。"""
    import tensorflow as tf

    weights = run_dir / "checkpoints" / f"interval_{interval:02d}_end.weights.h5"
    if not weights.exists():
        return None
    problem = get_problem(str(config["equation"]["name"]))
    network = build_mlp_from_config(config)
    model = RKNetwork(
        network, problem, stages=int(config["model"]["rk_stages"]), dtype=str(config["model"]["dtype"])
    )
    _ = model(tf.constant(np.zeros((1, 1), dtype=np.float32)))
    model.load_weights(str(weights))
    return model


def compute_residual_field(
    model, x: np.ndarray, dt: float, u_start_values: np.ndarray
) -> np.ndarray:
    """在给定空间网格上计算全部 RK stage 残差的 RMS（与 RAR 的 all_rms 评分口径一致）。

    必须传入**上一时刻的真实标签** `u_start_values`；
    若用零向量代替，会给残差加入一个与上一时刻解形状相同的常数项，
    从而系统性地污染残差的空间分布。
    """
    import tensorflow as tf

    from src.experiments.run_enhanced_sr_train import compute_residual_stack

    dtype = model.dtype
    xt = tf.constant(x.reshape(-1, 1), dtype=dtype)
    batch = {
        "x": xt,
        "u_start": tf.constant(u_start_values.reshape(-1, 1), dtype=dtype),
        "dt": tf.constant(np.full((x.shape[0], 1), dt), dtype=dtype),
        "x_left": tf.constant([[float(x.min())]], dtype=dtype),
        "x_right": tf.constant([[float(x.max())]], dtype=dtype),
    }
    stack = compute_residual_stack(model, batch).numpy()
    return np.sqrt(np.mean(stack**2, axis=1))


def main() -> None:
    print("=" * 78)
    print("RAR 诊断：验证「按残差选点」的前提")
    print("=" * 78)

    run_dir = RUNS["c250"]
    config = load_yaml(run_dir / "config.resolved.json")
    dt = float(config["train"]["delta_t"])
    pred = np.load(run_dir / "prediction.npy")
    ref = np.load(run_dir / "reference.npy")
    x = np.load(run_dir / "x_grid.npy").reshape(-1)
    events = [
        json.loads(line)
        for line in (run_dir / "train_history.jsonl").read_text(encoding="utf-8").splitlines()
        if '"phase": "rar"' in line
    ]

    # ---------------- 诊断 A ----------------
    print("\n" + "-" * 78)
    print("诊断 A：残差评分的空间分布 vs 真实误差的空间分布")
    print("-" * 78)
    print("说明：用每个区间末保存的模型，在该时刻的网格上计算残差 RMS，")
    print("      与同一时刻的真实误差比较空间相关性（Spearman）。\n")
    print(f"{'区间':>4s} {'输出时刻':>8s} {'残差-误差秩相关':>16s} {'结论':>10s}")
    correlations = []
    for interval in range(8):
        model = load_interval_model(run_dir, interval, config)
        if model is None:
            continue
        # 第 interval 个区间把 row `interval` 推进到 row `interval+1`。
        # 时间标注约定与其他诊断脚本一致：用**输出行**的时刻 t = 0.1*(interval+2) = 0.2 + 0.1*interval。
        # （曾误写成 0.1*(interval+1)，整体少标一行。）
        t_end = interval + 1
        residual = compute_residual_field(model, x, dt, ref[interval])
        true_err = np.abs(pred[t_end] - ref[t_end])
        rho = spearman(residual, true_err)
        correlations.append(rho)
        verdict = "正相关" if rho > 0.3 else ("弱" if rho > 0 else "无关/负")
        print(f"{interval:>4d} {0.2 + 0.1 * interval:>6.1f} {rho:>16.3f} {verdict:>10s}")
    if correlations:
        print(f"\n  平均秩相关 = {np.mean(correlations):.3f}")
        print(f"  判定：{'✅ 残差可作为误差代理' if np.mean(correlations) > 0.3 else '⚠️ 相关性弱，按残差选点的前提不足'}")

    # ---------------- 诊断 A 补充：RAR 实际选点的误差增益 ----------------
    print("\n" + "-" * 78)
    print("诊断 A 补充：RAR 实际选出的点在真实误差上是否更差")
    print("-" * 78)
    print(f"{'区间':>4s} {'触发':>6s} {'选点误差/全体':>14s} {'选点|x|均值':>12s}")
    gains = []
    for e in events:
        interval = int(e["interval"])
        t_end = interval + 1
        true_err = np.abs(pred[t_end] - ref[t_end])
        idx = [int(np.argmin(np.abs(x - sx))) for sx in e["selected_x"]]
        gain = true_err[idx].mean() / true_err.mean()
        gains.append(gain)
        print(f"{interval:>4d} {e['trigger'].split('_')[-1]:>6s} {gain:>13.2f}x {np.abs(e['selected_x']).mean():>12.3f}")
    print(f"\n  平均增益 = {np.mean(gains):.2f}x")
    print(f"  判定：{'✅ 选点确实落在高误差区' if np.mean(gains) > 1.5 else '⚠️ 选点未显著偏向高误差区'}")

    # ---------------- 诊断 B ----------------
    print("\n" + "-" * 78)
    print("诊断 B：误差在区间内的放大特性（跨 5 个 seed 基线）")
    print("-" * 78)
    print(f"{'时刻':>6s} {'跨seed均值':>12s} {'区间放大倍数':>14s} {'CV':>7s}")
    err_matrix = {}
    time_grid = None
    for seed in BASELINE_SEEDS:
        d = REPO_ROOT / f"code/enhance_sr_pinn_rk/outputs/burgers_q50_seed{seed}_n250_unified_baseline"
        metrics = json.loads((d / "eval_metrics.json").read_text())
        err_matrix[seed] = np.array(metrics["step_relative_errors"])
        time_grid = metrics["time_grid"]
    # 行索引约定（已核对）：row0 = t=0.1 是**给定初值**（prediction 直接取自参考解，误差恒 0），
    # row k = t = 0.1 + 0.1*k，共 9 行，最后一个区间是 t=0.8 -> 0.9。
    # 因此第 k 个区间的输入是 row k-1、输出是 row k。
    for k in range(1, len(time_grid)):
        vals = np.array([err_matrix[s][k] for s in BASELINE_SEEDS])
        prev = np.array([err_matrix[s][k - 1] for s in BASELINE_SEEDS]).mean()
        ratio = "n/a（输入为精确初值）" if prev == 0 else f"{vals.mean() / prev:.2f}x"
        print(f"{time_grid[k]:>6.1f} {vals.mean():>12.4e} {ratio:>14s} {vals.std(ddof=1) / vals.mean():>7.2f}")
    print(f"\n  注：t={time_grid[0]:.1f} 是给定初值（误差恒 0），区间 1 的「放大倍数」无定义。")
    # ---------------- 诊断 C ----------------
    print("\n" + "-" * 78)
    print("诊断 C：残差阈值触发是否有信号")
    print("-" * 78)
    print(f"{'区间':>4s} {'触发':>6s} {'max候选残差':>13s} {'mean候选残差':>13s} {'max/mean':>9s}")
    maxes = []
    for e in events:
        mx, mn = e["max_candidate_score"], e["mean_candidate_score"]
        maxes.append(mx)
        print(f"{e['interval']:>4d} {e['trigger'].split('_')[-1]:>6s} {mx:>13.4e} {mn:>13.4e} {mx / mn:>9.1f}")
    maxes = np.array(maxes)
    print(f"\n  首末 max 残差比 = {maxes[0] / maxes[-1]:.1f}x  （{'✅ 单调下降，有阈值信号' if maxes[0] > maxes[-1] else '⚠️ 无下降趋势'}）")
    # 若用「首区间均值的一半」作阈值，会跳过后几次？
    thr = maxes[:2].mean() * 0.5
    skipped = int((maxes[2:] < thr).sum())
    print(f"  若阈值 = 首两次 max 均值 × 0.5 = {thr:.3e}，则后续 {len(maxes) - 2} 次中有 {skipped} 次会被跳过")


if __name__ == "__main__":
    main()
