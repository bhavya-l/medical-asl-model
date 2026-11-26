# Confidence and rejection

Selected [tcn-baseline-s0.pt](../models/tcn-baseline-s0.pt) by macro-F1 on the original validation clips (83.08%). The same saved model produced all predictions in this comparison.

Temperature and both cutoffs were fitted on the 190 validation clips, targeting 80% coverage. The raw cutoff is 0.9204. The calibrated cutoff is 0.6245 at temperature 2.1768. A prediction at or above its cutoff is accepted. Both rejection policies withhold clips with no usable landmarks.

| Split | Policy | Accepted / clips | Coverage | Accuracy among accepted | Wrong answers |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | Always predict | 190 / 190 | 100.00% | 83.68% | 31 |
| Validation | Raw confidence | 152 / 190 | 80.00% | 92.76% | 11 |
| Validation | Calibrated confidence | 152 / 190 | 80.00% | 92.11% | 12 |
| Official test | Always predict | 608 / 608 | 100.00% | 75.66% | 148 |
| Official test | Raw confidence | 419 / 608 | 68.91% | 89.74% | 43 |
| Official test | Calibrated confidence | 419 / 608 | 68.91% | 90.93% | 38 |
| Unfamiliar signs | Always predict | 88 / 88 | 100.00% | — | 88 |
| Unfamiliar signs | Raw confidence | 44 / 88 | 50.00% | — | 44 |
| Unfamiliar signs | Calibrated confidence | 45 / 88 | 51.14% | — | 45 |

Coverage is the share of clips receiving a suggestion. For unfamiliar signs, every accepted known-label suggestion counts as a wrong answer. The cutoffs were set at the same validation target, and the measured coverage can differ on test.

| Split | Confidence | Negative log-likelihood | Calibration error (10 bins) |
| --- | --- | ---: | ---: |
| Validation | Raw confidence | 0.8743 | 9.52% |
| Validation | Calibrated confidence | 0.6066 | 5.34% |
| Official test | Raw confidence | 1.3729 | 14.72% |
| Official test | Calibrated confidence | 0.9146 | 4.06% |

The unfamiliar-sign check uses 88 clips, one per sign and official test signer, for APPLE, BIRD, BOOK, CAR, FLOWER, RAIN, SCHOOL, TREE. It measures false acceptance for this small set of signs.

[Settings](settings.json) · [Metrics](metrics.csv) · [Clip decisions](predictions.csv) · [Held-out risk and coverage plot](risk-coverage.png)
