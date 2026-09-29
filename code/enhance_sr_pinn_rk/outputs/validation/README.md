# Validation Outputs

This directory contains validation, screening, and diagnostic artifacts only.
Complete multi-interval experiment outputs remain directly under `outputs/`.

- `initial_condition/`: teacher, phase-corrected teacher, and exact-state checks.
- `paired_rar_screen/`: low-cost single-interval paired-RAR screens.
- `screen_runs/`: truncated propagation screens, created when those configs run.
- `propagation_comparison/`: derived comparison tables.
- `single_interval_alignment/`: trainer-alignment validation artifacts.
- `discarded_t04_random_init/`: invalidated historical runs that did not load
  the preceding interval checkpoint.
