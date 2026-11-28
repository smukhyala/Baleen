# v2 analysis: pilot_v2_rehearsal_16seeds

**DEV-ONLY REHEARSAL (not a confirmatory result).** Run at git `1ea70979`, clean manifest, 0 validation errors; analysis seed = test_seed 777240; 10000 bootstrap resamples.

- **Primary** (E_fs - random_freq, K = 5, D = 8000): mean +0.273 per question, 95% bootstrap CI [+0.172, +0.380], t p = 1.857e-05, sign-flip p = 3.052e-05, 16/16 partitions positive. **Decision: supported.**
- **Guard** (K = 20): mean +0.011, t p = 0.8707. Not triggered.
- **Secondary** (Holm as one family of 4):
  - init main effect (K = 5, D = 8000): +0.231, t p = 0.0002807, Holm p = 0.001123
  - surrogate main effect (K = 5, D = 8000): +0.122, t p = 0.001692, Holm p = 0.005077
  - interaction (K = 5, D = 8000): +0.045, t p = 0.5313, Holm p = 0.7778
  - E_fs - random_freq (K = 5, D = 2000): +0.039, t p = 0.3889, Holm p = 0.7778
