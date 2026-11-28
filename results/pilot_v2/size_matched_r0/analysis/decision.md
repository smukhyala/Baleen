# v2 analysis: pilot_v2_size_matched_r0

**DEV-ONLY REHEARSAL (not a confirmatory result).** Run at git `ec87925b`, clean manifest, 0 validation errors; analysis seed = test_seed 777210; 2000 bootstrap resamples.

- **Primary** (E_fs - random_freq, K = 5, D = 8000): mean +0.304 per question, 95% bootstrap CI [+0.054, +0.541], t p = 0.01142, sign-flip p = 0.01358, 12/16 partitions positive. **Decision: supported.**
- **Guard** (K = 20): mean +0.135, t p = 0.606. Not triggered.
- **Secondary** (Holm as one family):
  - init main effect (K = 5, D = 8000): +0.145, t p = 0.1046, Holm p = 0.4184
  - surrogate main effect (K = 5, D = 8000): +0.082, t p = 0.3988, Holm p = 0.4279
  - interaction (K = 5, D = 8000): -0.214, t p = 0.1352, Holm p = 0.4184
  - E_fs - random_freq (K = 5, D = 2000): +0.174, t p = 0.2139, Holm p = 0.4279
