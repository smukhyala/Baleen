# v2 analysis: confirm_dryrun_f3

**NOT CONFIRMATORY (config hash not registered or pools file not the sealed one).** Run at git `c428b75c`, clean manifest, 0 validation errors; analysis seed = test_seed 2017445346012512033; 10000 bootstrap resamples.

- **Primary** (E_fs - random_freq, K = 5, D = 8000): mean +0.187 per question, 95% bootstrap CI [+0.025, +0.356], t p = 0.03371, sign-flip p = 0.03186, 12/16 partitions positive. **Decision: supported.**
- **Guard** (K = 20): mean +0.093, t p = 0.6061. Not triggered.
- **Secondary** (Holm as one family of 5):
  - init main effect (K = 5, D = 8000): +0.133, t p = 0.1162, Holm p = 0.4646
  - surrogate main effect (K = 5, D = 8000): +0.095, t p = 0.2031, Holm p = 0.6093
  - interaction (K = 5, D = 8000): -0.141, t p = 0.3054, Holm p = 0.6109
  - E_fs - random_freq (K = 5, D = 2000): +0.002, t p = 0.9689, Holm p = 0.9689
  - f1_fuzzy: E_fs - random_freq (K = 5, D = 8000): +0.337, t p = 0.0002378, Holm p = 0.001189
