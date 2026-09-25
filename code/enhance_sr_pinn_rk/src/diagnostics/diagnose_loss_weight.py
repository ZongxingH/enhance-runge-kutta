"""损失权重诊断：无加权 MSE 下，激波核是否把损失「绑架」了。

背景
----
损失是**无加权的** RK 残差 MSE，所以每个训练点对损失的贡献 = r_i^2。
而 §4.2 测出「激波核残差 ≈ 光滑区的 11-15 倍」，
于是核内一点的权重 ≈ 15^2 ≈ 225 倍于光滑区一点——本脚本就是去量这件事到底有多严重。

⚠️ **`u_start` 必须用训练时的真实来源**（区间 0 = 初值样条；区间 i>=1 = teacher 输出）。
RAR 加点用的是 `candidate_source: continuous`（网格外连续点），
若用「参考解在最近 256 网格点上的取值」代替，激波两侧会跳变，
把核内损失占比从真实的 33-47% 抬到 97-99%（本脚本 2026-09-25 曾因此给出一版错误结论）。

本脚本回答三个问题（全部基于已存产物，不训练）：

  1. 每个区间末，训练集上各区域的 **点数占比 vs 损失占比**（核 / 中段 / 远场）
  2. 改进 RAR 相对基线，这个占比是否被激波核吞掉（即解释 t=0.5->0.6 的翻转）
  3. RAR 选中的点，其残差（以及权重 r^2）相对核内平均点是多少倍

数据来源
--------
  outputs/burgers_q50_seed42_n250_unified_baseline/
  outputs/burgers_q50_seed42_n250_unified_c250_300_600/
    - train_metadata.json 的 initial_training_indices / rar_events（含 removed_x, selected_x）
    - checkpoints/interval_XX_end.weights.h5（该区间末模型）
    - reference.npy（各时刻真值，用作 u_start）

用法
----
    python code/enhance_sr_pinn_rk/src/diagnostics/diagnose_loss_weight.py

不启动训练，约 1 分钟（需加载 16 个模型）。
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
COMMON_SRC = REPO_ROOT / "code" / "common_tf"
if str(COMMON_SRC) not in sys.path:
    sys.path.insert(0, str(COMMON_SRC))

from src.models.mlp import build_mlp_from_config  # noqa: E402
from src.models.rk import RKNetwork  # noqa: E402
from src.utils.io import load_yaml  # noqa: E402
from src.data.problems import get_problem  # noqa: E402

DIAG = Path(__file__).resolve().parent
if str(DIAG) not in sys.path:
    sys.path.insert(0, str(DIAG))
from diagnose_rar import compute_residual_field  # noqa: E402

RUNS = {
    "基线": REPO_ROOT / "code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_baseline",
    "改进RAR": REPO_ROOT / "code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_c250_300_600",
    "RAR+梯度": REPO_ROOT / "code/enhance_sr_pinn_rk/outputs/burgers_q50_seed42_n250_unified_c250_300_600_grad",
}

CORE = 0.02  # |x| <= 0.02 激波核
MID_LO, MID_HI = 0.06, 0.30  # 中段
TOL = 1e-9


_MODEL_CACHE: dict = {}


def load_interval_model(run_dir: Path, interval: int, config: dict):
    import tensorflow as tf

    key = (str(run_dir), interval)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    weights = run_dir / "checkpoints" / f"interval_{interval:02d}_end.weights.h5"
    if not weights.exists():
        _MODEL_CACHE[key] = None
        return None
    problem = get_problem(str(config["equation"]["name"]))
    network = build_mlp_from_config(config)
    model = RKNetwork(
        network, problem, stages=int(config["model"]["rk_stages"]), dtype=str(config["model"]["dtype"])
    )
    _ = model(tf.constant(np.zeros((1, 1), dtype=np.float32)))
    model.load_weights(str(weights))
    _MODEL_CACHE[key] = model
    return model


def u_start_values(
    run_dir: Path, config: dict, interval: int, x_train: np.ndarray, ref: np.ndarray, x_grid: np.ndarray
) -> np.ndarray:
    """重建训练时用的 u_start。

    区间 0：t=0.1 的**给定初值**（对 reference[0] 做自然三次样条，与 trainer 一致）。
    区间 i>=1：teacher（即第 i-1 个区间末的模型）在该时刻的输出。
    """
    import tensorflow as tf
    from scipy.interpolate import CubicSpline

    if interval == 0:
        spline = CubicSpline(x_grid.reshape(-1), ref[0].reshape(-1), bc_type="natural")
        return spline(x_train.reshape(-1)).reshape(-1)
    teacher = load_interval_model(run_dir, interval - 1, config)
    if teacher is None:
        raise FileNotFoundError(f"缺少区间 {interval - 1} 的 teacher 权重：{run_dir}")
    out = teacher.next_solution(tf.constant(x_train.reshape(-1, 1), dtype=teacher.dtype))
    return out.numpy().reshape(-1)


def rebuild_training_x(meta: dict, x_grid: np.ndarray, interval: int) -> np.ndarray:
    """重建第 interval 个区间**结束时**的训练集（base 点 + 该区间全部 RAR 事件）。"""
    events = defaultdict(list)
    for e in meta.get("rar_events") or []:
        events[int(e["interval"])].append(e)
    active = [float(v) for v in x_grid[meta["initial_training_indices"]]]
    for e in events[interval]:
        for rx in e["removed_x"]:
            if not active:
                break
            arr = np.asarray(active)
            j = int(np.argmin(np.abs(arr - float(rx))))
            if abs(arr[j] - float(rx)) < TOL:
                active.pop(j)
        active.extend(float(v) for v in e["selected_x"])
    return np.sort(np.asarray(active))


def region_mask(x: np.ndarray) -> dict:
    ax = np.abs(x)
    return {
        "激波核 |x|<=0.02": ax <= CORE,
        "过渡 0.02<|x|<=0.06": (ax > CORE) & (ax <= MID_LO),
        "中段 0.06<|x|<=0.3": (ax > MID_LO) & (ax <= MID_HI),
        "远场 |x|>0.3": ax > MID_HI,
    }


def main() -> None:
    print("=" * 92)
    print("损失权重诊断：无加权 MSE 下各区域对损失的贡献占比")
    print("=" * 92)
    print("贡献 = sum(r_i^2) / sum_all(r^2)，与训练损失的空间构成一致（无加权、逐点等权求和）。\n")

    header = f"{'臂':>8} {'区间':>4} {'输出时刻':>5} " + " ".join(
        f"{name.split()[0]:>18}" for name in ("激波核", "过渡", "中段", "远场")
    )
    print(header)

    records = {}
    for arm, run_dir in RUNS.items():
        config = load_yaml(run_dir / "config.resolved.json")
        dt = float(config["train"]["delta_t"])
        ref = np.load(run_dir / "reference.npy")
        x_grid = np.load(run_dir / "x_grid.npy").reshape(-1)
        meta = json.loads((run_dir / "train_metadata.json").read_text(encoding="utf-8"))
        records[arm] = {}
        for interval in range(8):
            model = load_interval_model(run_dir, interval, config)
            if model is None:
                continue
            x_train = rebuild_training_x(meta, x_grid, interval)
            u0 = u_start_values(run_dir, config, interval, x_train, ref, x_grid)
            r = compute_residual_field(model, x_train, dt, u0)
            w = r**2
            total = float(w.sum())
            masks = region_mask(x_train)
            cells = []
            entry = {"n": int(x_train.shape[0]), "regions": {}}
            for name, m in masks.items():
                share = float(w[m].sum() / total) if total > 0 else float("nan")
                entry["regions"][name] = {
                    "n": int(m.sum()),
                    "n_share": float(m.sum() / x_train.shape[0]),
                    "w_share": share,
                    "rms": float(np.sqrt(np.mean(r[m] ** 2))) if m.any() else float("nan"),
                }
                cells.append(f"{m.sum():>3d}pt {100 * share:>5.1f}%")
            records[arm][interval] = entry
            # 时间标注约定与其他诊断脚本一致：第 interval 个区间把 row `interval` 推进到
            # row `interval+1`，即输出时刻 t = 0.2 + 0.1*interval。
            print(f"{arm:>8} {interval:>4d} {0.2 + 0.1 * interval:>5.1f} " + " ".join(f"{c:>18}" for c in cells))
        print()

    print("-" * 92)
    print("对照：核内损失占比 减去 核内点数占比（正值 = 被过度加权）")
    print("-" * 92)
    print(f"{'区间':>4} {'时刻':>5} {'基线':>10} {'改进RAR':>10} {'差':>10}")
    for interval in range(8):
        row = []
        for arm in RUNS:
            e = records.get(arm, {}).get(interval)
            if e is None:
                row.append(float("nan"))
                continue
            core = e["regions"]["激波核 |x|<=0.02"]
            row.append(core["w_share"] - core["n_share"])
        print(f"{interval:>4d} {0.2 + 0.1 * interval:>5.1f} {100 * row[0]:>9.1f}% {100 * row[1]:>9.1f}% {100 * (row[1] - row[0]):>9.1f}%")

    print("\n" + "-" * 92)
    print("RAR 选中的点：残差 与 权重(r^2) 相对核内平均点的倍数")
    print("-" * 92)
    run_dir = RUNS["改进RAR"]
    config = load_yaml(run_dir / "config.resolved.json")
    dt = float(config["train"]["delta_t"])
    ref = np.load(run_dir / "reference.npy")
    meta = json.loads((run_dir / "train_metadata.json").read_text(encoding="utf-8"))
    x_grid = np.load(run_dir / "x_grid.npy").reshape(-1)
    print(f"{'区间':>4} {'触发':>10} {'选点数':>6} {'选点残差':>11} {'核内均值':>11} {'残差倍数':>9} {'权重倍数':>9} {'在核内':>7}")
    factors = []
    for e in meta["rar_events"]:
        interval = int(e["interval"])
        model = load_interval_model(run_dir, interval, config)
        x_train = rebuild_training_x(meta, x_grid, interval)
        u0 = u_start_values(run_dir, config, interval, x_train, ref, x_grid)
        r = compute_residual_field(model, x_train, dt, u0)
        sel = np.asarray(e["selected_x"])
        u0_sel = u_start_values(run_dir, config, interval, sel, ref, x_grid)
        r_sel = compute_residual_field(model, sel, dt, u0_sel)
        core = np.abs(x_train) <= CORE
        r_core = float(np.sqrt(np.mean(r[core] ** 2))) if core.any() else float("nan")
        r_sel_rms = float(np.sqrt(np.mean(r_sel**2)))
        f = r_sel_rms / r_core if r_core > 0 else float("nan")
        factors.append(f)
        in_core = float(np.mean(np.abs(sel) <= CORE))
        print(
            f"{interval:>4d} {str(e['trigger']):>10} {len(sel):>6d} {r_sel_rms:>11.4e} {r_core:>11.4e} "
            f"{f:>8.2f}x {f**2:>8.2f}x {100 * in_core:>6.0f}%"
        )
    print(f"\n  选点残差 / 核内平均残差 = {np.nanmean(factors):.2f}x（权重 = 其平方 {np.nanmean(factors) ** 2:.1f}x）")


if __name__ == "__main__":
    main()
