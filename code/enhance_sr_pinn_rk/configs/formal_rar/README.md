# Formal RAR Pairing Configurations

Frozen formal seed panel: `101, 1009, 5003, 12007, 65537`.

- `*_formal_random_replace.yaml`: R, random selection and random removal.
- `*_formal_residual_replace.yaml`: C, residual selection and low-residual removal.

Both arms keep 250 points and replace 15 points at Adam step 300 and 10 points
at step 600 in every interval. Gradient enhancement is disabled. The existing A
outputs under `outputs/formal_gradient/` are reused as the baseline.

Outputs are written under `code/enhance_sr_pinn_rk/outputs/formal_rar/`.
