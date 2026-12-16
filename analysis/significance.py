"""McNemar test and paired normal-approximation 95% CI from discordant counts (hard split, n=353, single greedy run)."""
from math import comb, sqrt
N = 353
for name, fixed, broke in [("9B", 44, 13)]:
    n = fixed + broke
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(fixed, broke) + 1)) / 2**n)
    d = (fixed - broke) / N
    se = sqrt((fixed + broke) / N - d * d) / sqrt(N)
    print(f"{name}: +{100*d:.1f} points, 95% CI [{100*(d-1.96*se):.1f}, {100*(d+1.96*se):.1f}], exact McNemar p={p:.1e}")

# Paired bootstrap (resampling questions). For 0/1 outcomes the discordant counts
# fully determine the paired differences, so per-question files are not needed.
import numpy as np
rng = np.random.default_rng(0)
print("paired bootstrap, 10,000 resamples:")
for name, fixed, broke in [("9B", 44, 13)]:
    s = rng.multinomial(N, [fixed / N, broke / N, 1 - (fixed + broke) / N], size=10_000)
    lo, hi = np.percentile(100 * (s[:, 0] - s[:, 1]) / N, [2.5, 97.5])
    print(f"{name}: 95% CI [{lo:.1f}, {hi:.1f}]")
