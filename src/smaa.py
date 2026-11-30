"""Stochastic multicriteria acceptability analysis (SMAA-2, after Lahdelma
et al.) with TOPSIS as the ranking rule: how often each candidate ranks first,
second, ... when both the measurements and the weights are uncertain.

Measurements: each criterion value of each candidate is drawn from a
triangular distribution over the interval benchmark.py recorded for it (the
bootstrap interval for sensitivity, FAR, faithfulness and stability; min /
median / max of the timing repeats for latency; quartiles over texts for
explanation time; size is exact). Draws are independent across candidates.

Weights, three scenarios:
  stated      the stated crisp weights, fixed: measurement uncertainty only;
  judgement   each weight drawn from its linguistic TFN (weights.py) and
              renormalised: uncertainty in the stated judgement;
  uninformed  flat Dirichlet weights: no preference information (SMAA-2).

Reported per scenario: rank acceptability indices (share of draws in which a
candidate takes each rank). For the uninformed scenario also the central
weight vector (mean weights under which a candidate ranks first) and the
confidence factor (share of measurement draws in which it ranks first under
its own central weights)."""

import json

import numpy as np

import weights as weighting
from paths import DECISION_MATRIX, RESULTS_DIR, ensure_dirs
from topsis import BENEFIT, topsis

SMAA = RESULTS_DIR / "smaa.json"
CANDIDATES = ["LogisticRegression", "LinearSVM", "XGBoost", "DistilBERT"]
N = 10000
SEED = 0


def interval(model, criterion):
    """(lo, mode, hi) of one measurement, as recorded by benchmark.py."""
    if criterion == "size_mb":
        s = model["crisp"]["size_mb"]
        return s, s, s
    lo, mid, hi = model["intervals"][criterion]
    return min(lo, mid), mid, max(hi, mid)


def sample_matrices(payload, criteria, rng, n):
    """(n, alternatives, criteria) array of measurement draws."""
    out = np.empty((n, len(CANDIDATES), len(criteria)))
    for i, name in enumerate(CANDIDATES):
        for j, c in enumerate(criteria):
            lo, mode, hi = interval(payload["models"][name], c)
            out[:, i, j] = mode if hi - lo < 1e-12 else rng.triangular(lo, mode, hi, size=n)
    return out


def topsis_batch(x, w, is_benefit):
    """Vector-normalised TOPSIS closeness for a batch of matrices.
    x: (n, m, k); w: (n, k) or (k,). Returns (n, m)."""
    r = x / np.sqrt((x ** 2).sum(axis=1, keepdims=True))
    v = r * (w[:, None, :] if w.ndim == 2 else w[None, None, :])
    best = np.where(is_benefit, v.max(axis=1), v.min(axis=1))[:, None, :]
    worst = np.where(is_benefit, v.min(axis=1), v.max(axis=1))[:, None, :]
    d_plus = np.sqrt(((v - best) ** 2).sum(axis=2))
    d_minus = np.sqrt(((v - worst) ** 2).sum(axis=2))
    return d_minus / (d_plus + d_minus)


def ranks(closeness):
    """Rank (0 = first) of each alternative in each draw."""
    return np.argsort(np.argsort(-closeness, axis=1), axis=1)


def acceptability(rank_draws):
    m = rank_draws.shape[1]
    return {name: [float(np.mean(rank_draws[:, i] == r)) for r in range(m)]
            for i, name in enumerate(CANDIDATES)}


def main():
    ensure_dirs()
    payload = json.loads(DECISION_MATRIX.read_text())
    criteria, directions = payload["criteria"], payload["directions"]
    is_benefit = np.array(directions) == BENEFIT
    rng = np.random.default_rng(SEED)
    stated = weighting.crisp_weights(criteria)

    # Check the batch TOPSIS against the reference implementation.
    point = np.array([[payload["models"][n]["crisp"][c] for c in criteria] for n in CANDIDATES])
    assert np.allclose(topsis_batch(point[None], stated, is_benefit)[0],
                       topsis(point, stated, directions)["closeness"])

    x = sample_matrices(payload, criteria, rng, N)
    tfn = weighting.fuzzy_weights(criteria)
    judged = np.stack([rng.triangular(a, b, c, size=N) if c > a else np.full(N, b)
                       for a, b, c in tfn], axis=1)
    judged /= judged.sum(axis=1, keepdims=True)
    uninformed = rng.dirichlet(np.ones(len(criteria)), size=N)

    results = {"n": N, "criteria": criteria, "candidates": CANDIDATES, "scenarios": {}}
    for scenario, w in (("stated", stated), ("judgement", judged), ("uninformed", uninformed)):
        r = ranks(topsis_batch(x, w, is_benefit))
        results["scenarios"][scenario] = {"rank_acceptability": acceptability(r)}
        if scenario == "uninformed":
            central, confidence = {}, {}
            for i, name in enumerate(CANDIDATES):
                first = r[:, i] == 0
                if not first.any():
                    central[name], confidence[name] = None, 0.0
                    continue
                wc = w[first].mean(axis=0)
                central[name] = dict(zip(criteria, map(float, wc)))
                confidence[name] = float(np.mean(ranks(topsis_batch(x, wc, is_benefit))[:, i] == 0))
            results["scenarios"][scenario]["central_weights"] = central
            results["scenarios"][scenario]["confidence_factor"] = confidence

    for scenario, s in results["scenarios"].items():
        print(f"\n{scenario}: rank acceptability (first, second, third, fourth)")
        for name, b in s["rank_acceptability"].items():
            print(f"  {name:20s} " + "  ".join(f"{100 * v:5.1f}%" for v in b))
        if "confidence_factor" in s:
            print("  confidence factors: " + ", ".join(f"{n} {v:.3f}" for n, v in s["confidence_factor"].items()))
            for name, wc in s["central_weights"].items():
                if wc:
                    print(f"  central weights {name:20s} " + ", ".join(f"{c} {v:.2f}" for c, v in wc.items()))

    with open(SMAA, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\nSaved to {SMAA}")


if __name__ == "__main__":
    main()
