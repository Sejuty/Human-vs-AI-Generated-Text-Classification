"""Significance tests shared across the project: Holm's step-down correction,
and the corrected resampled t-test for comparing models over re-drawn splits."""

from itertools import combinations

import numpy as np
from scipy.stats import t as student_t


def holm(pvalues, alpha=0.05):
    """Holm's step-down procedure. Returns, in input order, the adjusted
    p-values and whether each hypothesis is rejected at `alpha`.

    The k-th smallest p (0-based) is multiplied by (m - k); adjusted values
    are then made monotone, so a hypothesis is rejected exactly when its
    adjusted p is below alpha."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adjusted[i] = running
    return adjusted, adjusted < alpha


def corrected_resampled_ttest(a, b, n_train, n_test):
    """Nadeau and Bengio's (2003) corrected resampled t-test.

    `a` and `b` are one score per re-drawn split for two models evaluated on
    the same splits. Because the training sets of different splits overlap,
    the per-split differences are correlated and the ordinary paired t-test
    is too liberal; the correction inflates the variance by n_test / n_train.
    Returns (mean difference a - b, t statistic, two-sided p)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    j = len(d)
    if j < 2:
        raise ValueError("need at least two splits")
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), float("inf") if d.mean() else 0.0, 0.0 if d.mean() else 1.0
    t = d.mean() / np.sqrt((1.0 / j + n_test / n_train) * var)
    p = 2 * student_t.sf(abs(t), df=j - 1)
    return float(d.mean()), float(t), float(p)


def pairwise_corrected_tests(scores, n_train, n_test, alpha=0.05):
    """Corrected resampled t-test for every pair of models, Holm-corrected.
    `scores` maps model name -> list of per-split scores (same split order)."""
    rows = []
    for a, b in combinations(scores, 2):
        diff, t, p = corrected_resampled_ttest(scores[a], scores[b], n_train, n_test)
        rows.append({"a": a, "b": b, "mean_diff": diff, "t": t, "p": p})
    adjusted, reject = holm([r["p"] for r in rows], alpha)
    for r, adj, rej in zip(rows, adjusted, reject):
        r["p_holm"] = float(adj)
        r["significant_holm"] = bool(rej)
    return rows


def _self_test():
    # Holm: textbook example p = (0.01, 0.04, 0.03, 0.005), m = 4.
    adj, rej = holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02]), adj
    assert list(rej) == [True, False, False, True], rej
    print("holm                 adjusted (0.03, 0.06, 0.06, 0.02)          ok")

    # Monotone and capped at 1.
    adj, _ = holm([0.9, 0.8, 0.7])
    assert np.all(adj <= 1.0) and np.allclose(adj, [1.0, 1.0, 1.0]), adj
    print("holm                 capped at 1, monotone                      ok")

    # Corrected t-test, worked by hand: differences 0.01..0.05, J = 5,
    # n_test / n_train = 0.25. mean 0.03, s^2 = 0.00025,
    # var = (0.2 + 0.25) * 0.00025 = 1.125e-4, t = 0.03 / 0.010607 = 2.828,
    # two-sided p on 4 df = 0.0474.
    diff, t, p = corrected_resampled_ttest([0.06, 0.07, 0.08, 0.09, 0.10],
                                           [0.05] * 5, n_train=400, n_test=100)
    assert np.isclose(diff, 0.03) and np.isclose(t, 2.8284, atol=1e-3), (diff, t)
    assert np.isclose(p, 0.0474, atol=5e-4), p
    print(f"corrected t-test     t = {t:.3f}, p = {p:.4f} (hand: 2.828, 0.0474) ok")

    # The correction must make the test more conservative than the naive one.
    naive_t = 0.03 / np.sqrt(0.00025 / 5)
    assert t < naive_t
    print("correction           more conservative than the naive t-test    ok")

    rows = pairwise_corrected_tests({"A": [0.9, 0.91, 0.92], "B": [0.8, 0.82, 0.81],
                                     "C": [0.85, 0.86, 0.84]}, 400, 100)
    assert len(rows) == 3 and all("p_holm" in r for r in rows)
    print("pairwise             three pairs, Holm-adjusted                 ok")
    print("\nAll stats.py self-tests passed.")


if __name__ == "__main__":
    _self_test()
