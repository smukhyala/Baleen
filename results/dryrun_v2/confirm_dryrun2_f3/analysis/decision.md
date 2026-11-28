# v2 analysis: confirm_dryrun2_f3

**NOT CONFIRMATORY (not a registered confirm_ run on the pinned sealed pools).** Run at git `99227430`, clean manifest, 0 validation errors, outputs match the manifest's sha256 anchors. The analysis seed is test_seed 3686672030032123037, with 10000 bootstrap resamples.

- **Primary** (E_fs - random_freq, K = 5, D = 8000): mean +0.282 per question, 95% bootstrap CI [+0.042, +0.567], t p = 0.04462, sign-flip p = 0.03604, 9/16 partitions positive. **Decision: supported.**
- **Guard** (K = 20): mean +0.153, t p = 0.4378. Not triggered.
- **Zero-answer test questions** (protocol step 6): 0 of 960.
- **Secondary** (Holm as one family of 5):
  - init main effect (K = 5, D = 8000): +0.164, t p = 0.02801, Holm p = 0.08402
  - surrogate main effect (K = 5, D = 8000): +0.195, t p = 0.008991, Holm p = 0.03596
  - interaction (K = 5, D = 8000): +0.152, t p = 0.2161, Holm p = 0.4323
  - E_fs - random_freq (K = 5, D = 2000): +0.099, t p = 0.3371, Holm p = 0.4323
  - f1_fuzzy: E_fs - random_freq (K = 5, D = 8000): +0.354, t p = 0.00509, Holm p = 0.02545
