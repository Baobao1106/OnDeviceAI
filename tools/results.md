# Results

Add a row after each merge into `main`. Quality is the 0 to 100 score from `score.py`; it does not include the speed
part. The total score is `0.8 × quality + speed`, where `speed = 20 · log(300 / t) / log(300 / t_fastest)`. Compute it
with `tools/total_score.py`.

To produce the numbers:

```bash
python run_eval.py --sets sets --out runs/<version> --cmd "python run.py --images {images} --out {out}" --score
```

Then read `runs/<version>/summary.json` (`mean_quality`, `mean_seconds`).

## History

| Date | Commit | Machine | Sets | Mean quality | Mean time (s) | Worst set |
|---|---|---|---|---|---|---|
| 2026-11-21 | `3135bfc` and first solve stage | Laptop (RTX 2050) | t01 to t10 | 76.79 | 67.6 | t01 (69.26) |
| 2026-11-27 | `42f832e` | Jetson Orin Nano | w0001 to w0010 | 96.83 | 129.8 | w0009 (92.72) |
| 2026-11-26 | `42f832e` | Laptop (RTX 2050) | 48 sets (t, x, m, y, z) | 97.03 | | t01 (87.97) |

The pipeline code of `42f832e` and `ae67a98` is the same (`ae67a98` only adds `tools/total_score.py`).

## Jetson, held-out sets w0001 to w0010 (`42f832e`)

| Set | Time (s) | PSNR (dB) | LPIPS | Tilt (°) | Quality |
|---|---|---|---|---|---|
| w0001 | 124.7 | 38.29 | 0.0293 | 1.36 | 97.07 |
| w0002 | 140.8 | 36.56 | 0.0186 | 0.50 | 98.14 |
| w0003 | 150.5 | 35.69 | 0.0179 | 1.11 | 98.21 |
| w0004 | 141.4 | 38.15 | 0.0155 | 1.26 | 98.45 |
| w0005 | 137.6 | 36.24 | 0.0300 | 0.86 | 97.00 |
| w0006 | 104.9 | 35.60 | 0.0289 | 0.25 | 97.11 |
| w0007 | 112.0 | 35.95 | 0.0248 | 0.51 | 97.52 |
| w0008 | 112.2 | 43.28 | 0.0218 | 1.49 | 97.82 |
| w0009 | 135.6 | 32.81 | 0.0181 | 0.36 | 92.72 |
| w0010 | 137.9 | 33.88 | 0.0291 | 0.60 | 94.28 |
| **Mean** | **129.8** | | | | **96.83** |

## Jetson, submission command (`ae67a98`)

Run from the team folder with network access blocked through proxy variables, on set t01: 156.5 s wall time,
2048×1024 output, tilt 0.31°, quality 87.82.

## Sample sets t01 to t10 on the laptop (`42f832e`)

| Set | Quality | Set | Quality |
|---|---|---|---|
| t01 | 87.97 | t06 | 97.79 |
| t02 | 97.74 | t07 | 93.04 |
| t03 | 97.93 | t08 | 98.49 |
| t04 | 97.68 | t09 | 97.87 |
| t05 | 98.21 | t10 | 97.99 |

Mean 96.47. t01 is the weakest set; the cause has not been identified.
