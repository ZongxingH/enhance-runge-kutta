"""Hash checkpoints used by the current thesis experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_ROOT = REPO_ROOT / "code/enhance_sr_pinn_rk/outputs"
MANIFEST = OUTPUT_ROOT / "validation/reproducibility/checkpoint_manifest.json"


def main() -> None:
    roots = [
        OUTPUT_ROOT / name
        for name in (
            "formal_gradient",
            "formal_allen_cahn",
            "formal_heat",
            "formal_viscosity",
            "modern_baseline/formal/dtpinn",
            "validation/timing",
            "validation/time_matched",
        )
    ]
    roots.extend(
        OUTPUT_ROOT / f"burgers_q50_seed{seed}_n250_unified_baseline"
        for seed in (42, 3407, 10086, 7, 2024)
    )
    roots.extend(
        OUTPUT_ROOT / f"allen_cahn_q50_seed{seed}_n200_formal_baseline"
        for seed in (101, 1009, 5003, 12007, 65537)
    )
    files = sorted({
        path
        for root in roots
        for pattern in ("*.weights.h5", "interval_*.pt")
        for path in root.rglob(pattern)
    })
    if not files:
        raise FileNotFoundError("No checkpoints found")

    entries = []
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        entries.append({
            "path": str(path.relative_to(REPO_ROOT)),
            "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        })

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps({"schema_version": 1, "count": len(entries), "checkpoints": entries}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(entries)} checkpoints -> {MANIFEST}")


if __name__ == "__main__":
    main()
