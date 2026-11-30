# v2 analysis: confirm_v2_f3

**CONFIRMATORY.** Run at git `84d28854`, clean manifest, 0 validation errors, outputs match the manifest's sha256 anchors. The analysis seed is test_seed 872097536786500358, with 10000 bootstrap resamples.

- **Primary** (E_fs - random_freq, K = 5, D = 8000): mean +0.132 per question, 95% bootstrap CI [+0.066, +0.199], t p = 9.955e-05, sign-flip p = 0.00011, 28/38 partitions positive. **Decision: supported.**
- **Guard** (K = 20): mean -0.009, t p = 0.8981. Not triggered.
- **Zero-answer test questions** (protocol step 6): 0 of 2280.
- **Secondary** (Holm as one family of 5):
  - init main effect (K = 5, D = 8000): +0.197, t p = 2.802e-09, Holm p = 1.401e-08
  - surrogate main effect (K = 5, D = 8000): +0.137, t p = 1.311e-08, Holm p = 5.244e-08
  - interaction (K = 5, D = 8000): -0.153, t p = 0.0004039, Holm p = 0.001212
  - E_fs - random_freq (K = 5, D = 2000): -0.039, t p = 0.1248, Holm p = 0.1248
  - f1_fuzzy: E_fs - random_freq (K = 5, D = 8000): +0.089, t p = 0.02233, Holm p = 0.04467
