"""单区间 L-BFGS 续训：判定"激波核降不下去"是不是优化预算不够。

背景
----
已跑的 8 个区间里，L-BFGS 全部因**达到迭代上限**而停止（`gtol=1e-8`，实际停在 1e-2~1e-1）。
两种读法对策完全不同：
  A. 预算不够        -> 加迭代上限（会作废已跑的 5 个基线）
  B. 预算花在激波上  -> 改损失结构
本脚本用**已存的权重**接着训，只改 L-BFGS 的迭代上限，不重跑整个实验。

做法
----
  teacher  = <run>/checkpoints/interval_{n-1:02d}_end.weights.h5   （提供该区间初值）
  model    = <run>/checkpoints/interval_{n:02d}_end.weights.h5     （已经过 1000 Adam + 350 L-BFGS）
  训练集   = 按 train_metadata.json 的 rar_events 重建该区间**冻结**的点集
  改动     = L-BFGS max_iter 350 -> --max-iter（其余参数逐字段不变）
  评估     = 该区间输出（t = 0.2 + 0.1n）相对参考解的相对 L2

**自检（必须先看）**：起始 loss 必须与 train_history.jsonl 里该区间 `lbfgsb` summary 的 loss
一致（本脚本会打印两者）。不一致说明重建与训练不符，结论不可用。

用法
----
    python code/enhance_sr_pinn_rk/src/experiments/continue_lbfgs.py \
        --run-dir code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_c250_300_600 \
        --interval 5 --max-iter 3000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
COMMON_SRC = REPO_ROOT / "code" / "common_tf"
if str(COMMON_SRC) not in sys.path:
    sys.path.insert(0, str(COMMON_SRC))

DIAG = REPO_ROOT / "code" / "enhance_sr_pinn_rk" / "src" / "diagnostics"
if str(DIAG) not in sys.path:
    sys.path.insert(0, str(DIAG))

from src.data.problems import get_problem  # noqa: E402
from src.models.mlp import build_mlp_from_config  # noqa: E402
from src.models.rk import RKNetwork  # noqa: E402
from src.optim.lbfgsb import minimize_lbfgsb  # noqa: E402
from src.utils.io import load_yaml  # noqa: E402

from diagnose_loss_weight import rebuild_training_x  # noqa: E402

TOL = 1e-9


def read_lbfgs_summary(run_dir: Path, interval: int) -> dict | None:
    path = run_dir / "train_history.jsonl"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if '"phase": "lbfgsb"' not in line:
            continue
        record = json.loads(line)
        if record.get("record_type") == "summary" and int(record.get("interval", -1)) == interval:
            return record
    return None


def build(run_dir: Path, interval: int, config: dict, seed: int):
    """按训练器的构造方式恢复 model 与 teacher，并加载已存权重。"""
    import tensorflow as tf

    from src.experiments.run_enhanced_sr_train import make_batch

    dtype = str(config["model"]["dtype"])
    problem = get_problem(str(config["equation"]["name"]))
    stages = int(config["model"]["rk_stages"])

    tf.random.set_seed(seed)

    def new_model():
        net = build_mlp_from_config(config)
        m = RKNetwork(net, problem, stages=stages, dtype=dtype)
        _ = m(tf.constant(np.zeros((1, 1), dtype=np.float32)))
        return m

    model, teacher = new_model(), new_model()
    ckpt = run_dir / "checkpoints"
    teacher.load_weights(str(ckpt / f"interval_{interval - 1:02d}_end.weights.h5"))
    model.load_weights(str(ckpt / f"interval_{interval:02d}_end.weights.h5"))

    x_grid = np.load(run_dir / "x_grid.npy").reshape(-1)
    ref = np.load(run_dir / "reference.npy")
    meta = json.loads((run_dir / "train_metadata.json").read_text(encoding="utf-8"))
    # 训练器里的 x_train 是 (N,1)（取自参考解的列向量），这里重建出的是 1-D，需还原形状
    x_train = rebuild_training_x(meta, x_grid, interval).reshape(-1, 1)

    u0 = teacher.next_solution(tf.constant(x_train, dtype=dtype)).numpy().reshape(-1)
    batch = make_batch(
        x_train,
        u0,
        float(config["train"]["delta_t"]),
        dtype,
        x_left_value=float(x_grid.min()),
        x_right_value=float(x_grid.max()),
    )
    return model, teacher, batch, x_grid, ref


def evaluate_interval(model, x_grid: np.ndarray, ref: np.ndarray, interval: int, dtype: str) -> dict:
    """该区间输出（t = 0.2 + 0.1*interval）的误差，分全域 / 激波层 / 中段 / 远场。"""
    import tensorflow as tf

    target = ref[interval + 1]
    pred = model.next_solution(tf.constant(x_grid.reshape(-1, 1), dtype=dtype)).numpy().reshape(-1)
    error = pred - target
    ax = np.abs(x_grid)
    masks = {
        "all": np.ones_like(ax, dtype=bool),
        "shock |x|<=0.06": ax <= 0.06,
        "mid 0.06<|x|<=0.3": (ax > 0.06) & (ax <= 0.3),
        "far |x|>0.3": ax > 0.3,
    }
    out = {}
    for name, m in masks.items():
        out[name] = float(np.linalg.norm(error[m]) / np.linalg.norm(target[m]))
    return out


def core_residual_rms(model, batch: dict, dtype: str) -> float:
    """该区间冻结训练集上，激波核 `|x|<=0.02` 的 RK 残差 RMS。"""
    from diagnose_rar import compute_residual_field

    x = np.asarray(batch["x"]).reshape(-1)
    core = np.abs(x) <= 0.02
    residual = compute_residual_field(
        model, x, float(np.asarray(batch["dt"]).reshape(-1)[0]), np.asarray(batch["u_start"]).reshape(-1)
    )
    return float(np.sqrt(np.mean(residual[core] ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--max-eval", type=int, default=0, help="默认 max_iter+50")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    import tensorflow as tf

    from src.experiments.run_enhanced_sr_train import compute_loss, enhancement_for_interval, enhancement_for_lbfgs

    run_dir = Path(args.run_dir).resolve()
    config = load_yaml(run_dir / "config.resolved.json")
    interval = int(args.interval)
    seed = int(config.get("experiment", {}).get("seed", 1234))
    dtype = str(config["model"]["dtype"])
    enhancement_cfg = config.get("enhancement", {}) or {}
    interval_enhancement_cfg = enhancement_for_interval(enhancement_cfg, interval)
    lbfgs_enhancement_cfg = enhancement_for_lbfgs(interval_enhancement_cfg, interval)
    later = config["optimizer"]["later_intervals"]
    lbfgs_cfg = (config["optimizer"]["initial_interval"] if interval == 0 else later).get("lbfgs", {})

    print("=" * 88)
    print(f"单区间 L-BFGS 续训：{run_dir.name}  区间 {interval}（输出 t = {0.2 + 0.1 * interval:.1f}）")
    print("=" * 88)
    print(f"原 max_iter = {int(lbfgs_cfg.get('max_iter', 0))}   ->   本次 max_iter = {args.max_iter}")
    print(f"梯度增强   = {bool((lbfgs_enhancement_cfg.get('gradient') or {}).get('enabled', False))}")
    print(f"点数       = 重建中 ...")

    model, _teacher, batch, x_grid, ref = build(run_dir, interval, config, seed)
    n_points = int(batch["x"].shape[0])
    print(f"点数       = {n_points}（与该区间冻结训练集一致）")

    loss_fn = lambda: compute_loss(model, str(config["equation"]["name"]), batch, lbfgs_enhancement_cfg)  # noqa: E731
    start_loss = float(loss_fn().numpy())
    summary = read_lbfgs_summary(run_dir, interval)
    expected = None if summary is None else float(summary["loss"])
    print()
    print(f"起始 loss（重建）      = {start_loss:.12e}")
    if expected is not None:
        rel = abs(start_loss - expected) / max(abs(expected), 1e-30)
        print(f"起始 loss（训练记录）  = {expected:.12e}   相对差 {rel:.3e}")
        print(f"自检：{'✅ 重建与训练一致，续训有效' if rel < 1e-6 else '❌ 不一致，结论不可用！'}")
        if rel >= 1e-6:
            raise SystemExit("重建 loss 与训练记录不符，停止（不要用这次的结果下结论）。")
    before_err = evaluate_interval(model, x_grid, ref, interval, dtype)
    before_core = core_residual_rms(model, batch, dtype)
    print()
    print(f"续训前：相对 L2（全域）  = {before_err['all']:.6e}")
    print(f"        相对 L2（激波层） = {before_err['shock |x|<=0.06']:.6e}")
    print(f"        激波核残差 RMS    = {before_core:.6e}")

    started = time.monotonic()

    def on_iter(record: dict) -> None:
        if args.log_every > 0 and int(record["iteration"]) % args.log_every == 0:
            print(
                f"  iter {int(record['iteration']):>5}  loss {float(record['loss']):.6e}  "
                f"|g|inf {float(record.get('grad_inf_norm', float('nan'))):.3e}  "
                f"{time.monotonic() - started:7.1f}s"
            )

    result = minimize_lbfgsb(
        model.trainable_variables,
        loss_fn,
        maxiter=int(args.max_iter),
        maxfun=int(args.max_eval) if args.max_eval > 0 else int(args.max_iter) + 50,
        ftol=float(lbfgs_cfg.get("ftol", 1.0e-12)),
        gtol=float(lbfgs_cfg.get("gtol", 1.0e-8)),
        log_every=0,
        maxcor=int(lbfgs_cfg.get("maxcor", 50)),
        iteration_callback=on_iter,
    )
    elapsed = time.monotonic() - started
    after_err = evaluate_interval(model, x_grid, ref, interval, dtype)
    after_core = core_residual_rms(model, batch, dtype)

    print()
    print("-" * 88)
    print(f"nit={int(result['nit'])}  nfev={int(result.get('nfev', -1))}  success={result.get('success')}")
    print(f"message = {result.get('message')}")
    print(f"loss    = {float(result['loss']):.12e}   （起始 {start_loss:.12e}，降到 {start_loss / max(float(result['loss']), 1e-30):.2f} 倍）")
    print(f"梯度∞   = {result.get('grad_inf_norm')}")
    print(f"耗时    = {elapsed / 60:.1f} 分钟")
    print()
    print(f"{'口径':<20} {'续训前':>13} {'续训后':>13} {'变化':>9}")
    for name in ("all", "shock |x|<=0.06", "mid 0.06<|x|<=0.3", "far |x|>0.3"):
        b, a = before_err[name], after_err[name]
        print(f"{name:<20} {b:>13.6e} {a:>13.6e} {100 * (a / b - 1):>8.2f}%")
    print(f"{'激波核残差 RMS':<20} {before_core:>13.6e} {after_core:>13.6e} {100 * (after_core / before_core - 1):>8.2f}%")
    print()
    print("判定：")
    if after_err["all"] < before_err["all"] * 0.95:
        print("  → 误差明显下降：瓶颈包含**优化预算**，调预算比调采样有效。")
    else:
        print("  → 误差基本不动：预算**不是**瓶颈，误差被结构卡住。")

    out = run_dir / f"continue_lbfgs_interval{interval}_iter{args.max_iter}.json"
    out.write_text(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "interval": interval,
                "output_time": 0.2 + 0.1 * interval,
                "n_points": n_points,
                "start_loss": start_loss,
                "recorded_start_loss": expected,
                "max_iter": int(args.max_iter),
                "nit": int(result["nit"]),
                "nfev": int(result.get("nfev", -1)),
                "success": bool(result.get("success")),
                "message": str(result.get("message")),
                "end_loss": float(result["loss"]),
                "grad_inf_norm": float(result.get("grad_inf_norm", float("nan"))),
                "before_error": before_err,
                "after_error": after_err,
                "before_core_residual_rms": before_core,
                "after_core_residual_rms": after_core,
                "elapsed_seconds": elapsed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
