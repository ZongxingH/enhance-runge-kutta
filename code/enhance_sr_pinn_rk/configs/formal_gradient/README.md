# Formal Gradient Pairing Configurations

Frozen formal seed panel:

```text
101, 1009, 5003, 12007, 65537
```

For each seed:

- `*_formal_baseline.yaml`: A, gradient and RAR disabled.
- `*_formal_gradient.yaml`: B, complete residual-gradient enhancement enabled only at interval 3, `w_G=0.001`, Adam-only, RAR disabled.

Outputs are written under `code/enhance_sr_pinn_rk/outputs/formal_gradient/`.
Run A and B with the same seed serially. Do not replace seeds based on results.
