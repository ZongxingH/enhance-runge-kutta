# Validation Configurations

This directory contains partial-run, screening, and diagnostic configurations.
They are not complete eight-interval experiment configurations.

- `*_screen_t06.yaml`: truncated propagation screens through `t=0.6`.
- `paired_rar_screen_*.yaml`: single-interval paired-RAR screens.
- `*_baseline_all_off.yaml`: single-interval trainer-alignment validation.
- `*_t04_rar_*.yaml`: discarded single-interval runs that started from a fresh
  model instead of the saved preceding-interval checkpoint. Their outputs are
  retained only as invalidated historical evidence.

Complete experiment configurations remain directly under `configs/`.
