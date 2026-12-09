| Dataset | Class | V2 (full) | Exp. 1 | Exp. 2 | Exp. 3 |
|---|---|---|---|---|---|
| PTB-XL (fold 10) | CD | 36.93% | 40.91% (+3.98) | 32.39% (−4.55) | 35.23% (−1.70) |
| PTB-XL (fold 10) | STTC | 64.16% | 59.73% (−4.42) | 55.31% (−8.85) | 58.85% (−5.31) |
| PTB-XL (fold 10) | HYP | 26.85% | 22.96% (−3.89) | 29.96% (+3.11) | 22.57% (−4.28) |
| Chapman | CD | 28.82% | 26.64% (−2.18) | 18.78% (−10.04) | 15.63% (−13.19) |
| Chapman | STTC | 64.49% | 61.10% (−3.39) | 63.60% (−0.89) | 71.99% (+7.51) |
| Chapman | HYP | 14.97% | 16.86% (+1.89) | 18.49% (+3.52) | 12.83% (−2.14) |
| Georgia | CD | 57.61% | 51.28% (−6.33) | 47.32% (−10.29) | 42.92% (−14.69) |
| Georgia | STTC | 58.07% | 51.55% (−6.52) | 48.13% (−9.93) | 53.98% (−4.09) |
| Georgia | HYP | 22.72% | 22.18% (−0.54) | 30.28% (+7.55) | 21.17% (−1.55) |

Metric: class recall (%). Exp. 1 removes positional encoding; Exp. 2 removes CNN fusion; Exp. 3 removes Transformer fusion. Parentheses show the supplied changes from full V2 in percentage points, in ablation-minus-full direction. All 36 recall values and 27 delta values are transcribed verbatim, retaining the supplied rounding rather than subtracting already rounded percentages.
Screenshot: /var/folders/5w/vk8w36ms7lg4857_5bhcjncm0000gr/T/codex-clipboard-432da3f1-e9de-4a72-bf21-2d0ed61a9b58.png
Existing report confirms metric identity: baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md.
