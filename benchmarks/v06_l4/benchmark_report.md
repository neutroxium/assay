# Assay v0.6.0 Empirical Benchmark Report

- **Status:** `ok`
- **Mode:** `full`
- **Assay version:** `0.6.0`
- **GPU / rate:** `NVIDIA L4` (4.80 CU/hr)
- **Budget:** `CAP_CU=9.5`, `STOP_CU=8.0`, `MAX_WALL_S=4200.0`
- **Elapsed:** `2242.44 s` (estimated `2.9899 CU`)

## Studies

| Run ID | Pair | Study | Status | Receipt Passed | Seconds | Key Empirical Metrics & Null Outcomes |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3_0.6b__study1_patching_circuits` | `qwen3_0.6b` | `study1_patching_circuits` | `ok` | `True` | 136.15 | p_suff=0.025, p_nec=0.025, o_proj=True, down_proj=False(kl_eq=True), AtP_rho=+0.83, p_inter=0.025 (backup=6) |
| `qwen3_0.6b__study2_lrh_4axis` | `qwen3_0.6b` | `study2_lrh_4axis` | `ok` | `True` | 166.37 | AUROC=1.000, p_Holm(R/E/S/X)=0.04/0.675/0.675/0.04, dissoc=True |
| `qwen3_0.6b__study3_basis_showdown` | `qwen3_0.6b` | `study3_basis_showdown` | `ok` | `True` | 190.86 | best(R/E/S)=linear_probe/linear_probe/native_mlp_neuron, min_p_Holm(E/S)=0.05/0.5 |
| `qwen3_0.6b__study4_transplant_geometry` | `qwen3_0.6b` | `study4_transplant_geometry` | `ok` | `True` | 459.78 | KL(T//B)=1.31, min_nt_p_Holm=1, diag_CKA=0.978 (min_p_Holm=0.0467) |
| `qwen3_0.6b__study5_tuned_lens` | `qwen3_0.6b` | `study5_tuned_lens` | `ok` | `True` | 29.07 | mean_KL_red=+1.92, min_p_Holm=0.05, passes=True |
| `qwen3_1.7b__study1_patching_circuits` | `qwen3_1.7b` | `study1_patching_circuits` | `ok` | `True` | 184.15 | p_suff=0.025, p_nec=0.025, o_proj=True, down_proj=False(kl_eq=True), AtP_rho=+0.92, p_inter=0.025 (backup=0) |
| `qwen3_1.7b__study2_lrh_4axis` | `qwen3_1.7b` | `study2_lrh_4axis` | `ok` | `True` | 176.90 | AUROC=1.000, p_Holm(R/E/S/X)=0.04/0.475/0.475/0.04, dissoc=True |
| `qwen3_1.7b__study3_basis_showdown` | `qwen3_1.7b` | `study3_basis_showdown` | `ok` | `True` | 154.18 | best(R/E/S)=linear_probe/linear_probe/fastica, min_p_Holm(E/S)=0.05/0.15 |
| `qwen3_1.7b__study4_transplant_geometry` | `qwen3_1.7b` | `study4_transplant_geometry` | `ok` | `True` | 656.96 | KL(T//B)=1.02, min_nt_p_Holm=0.05, diag_CKA=0.984 (min_p_Holm=0.0467) |
| `qwen3_1.7b__study5_tuned_lens` | `qwen3_1.7b` | `study5_tuned_lens` | `ok` | `True` | 38.74 | mean_KL_red=+3.29, min_p_Holm=0.05, passes=True |
