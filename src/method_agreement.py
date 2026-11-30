"""Does the selection depend on TOPSIS, or on the stated weights?

Ranks the four candidates on the main run's decision matrix with four MCDM
methods and three weightings, and reports Kendall's tau of each ranking
against TOPSIS under the stated weights.

Methods
  TOPSIS       vector normalisation (as in select_model.py);
  VIKOR        compromise ranking by Q with v = 0.5 (Opricovic and Tzeng);
  PROMETHEE II net outranking flow with a linear preference function over
               each criterion's range (Brans and Vincke);
  Borda        weighted Borda count: each criterion awards m-1, ..., 0 points
               by rank, multiplied by its weight.
Weightings
  stated       the linguistic judgement of weights.py;
  entropy      Shannon-entropy weights, from the spread of each column;
  CRITIC       standard deviation times conflict with the other criteria.
The two objective weightings use only the four candidates' values, so they
reward whichever criteria happen to vary most among them."""

import json
from itertools import product

import numpy as np
from scipy.stats import kendalltau

import weights as weighting
from paths import DECISION_MATRIX, RESULTS_DIR, ensure_dirs
from topsis import BENEFIT, topsis

METHOD_AGREEMENT = RESULTS_DIR / "method_agreement.json"
CANDIDATES = ["LogisticRegression", "LinearSVM", "XGBoost", "DistilBERT"]


def benefit_form(x, is_benefit):
    """Min-max scale every column to [0, 1] with 1 best."""
    lo, hi = x.min(axis=0), x.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.where(is_benefit, (x - lo) / span, (hi - x) / span)


def entropy_weights(x):
    p = x / x.sum(axis=0)
    e = -(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=0) / np.log(len(x))
    d = 1.0 - e
    return d / d.sum()


def critic_weights(x, is_benefit):
    z = benefit_form(x, is_benefit)
    sd = z.std(axis=0, ddof=1)
    corr = np.nan_to_num(np.corrcoef(z, rowvar=False), nan=0.0)
    c = sd * (1.0 - corr).sum(axis=0)
    return c / c.sum()


def vikor(x, w, is_benefit, v=0.5):
    z = benefit_form(x, is_benefit)          # 1 = best, 0 = worst
    gap = w * (1.0 - z)
    s, r = gap.sum(axis=1), gap.max(axis=1)
    q = (v * (s - s.min()) / max(s.max() - s.min(), 1e-12)
         + (1 - v) * (r - r.min()) / max(r.max() - r.min(), 1e-12))
    return -q                                # higher = better


def promethee(x, w, is_benefit):
    z = benefit_form(x, is_benefit)
    m = len(x)
    pref = np.clip(z[:, None, :] - z[None, :, :], 0.0, 1.0)   # P_j(a, b), linear over the range
    pi = (pref * w).sum(axis=2)
    return (pi.sum(axis=1) - pi.sum(axis=0)) / (m - 1)          # net flow


def borda(x, w, is_benefit):
    z = benefit_form(x, is_benefit)
    points = np.argsort(np.argsort(z, axis=0), axis=0)          # 0 for worst, m-1 for best
    return (points * w).sum(axis=1)


def main():
    ensure_dirs()
    payload = json.loads(DECISION_MATRIX.read_text())
    criteria, directions = payload["criteria"], payload["directions"]
    is_benefit = np.array(directions) == BENEFIT
    x = np.array([[payload["models"][n]["crisp"][c] for c in criteria] for n in CANDIDATES])

    weightings = {"stated": weighting.crisp_weights(criteria),
                  "entropy": entropy_weights(x),
                  "CRITIC": critic_weights(x, is_benefit)}
    methods = {"TOPSIS": lambda w: topsis(x, w, directions)["closeness"],
               "VIKOR": lambda w: vikor(x, w, is_benefit),
               "PROMETHEE II": lambda w: promethee(x, w, is_benefit),
               "Borda": lambda w: borda(x, w, is_benefit)}

    reference = methods["TOPSIS"](weightings["stated"])
    rows = []
    for (wname, w), (mname, method) in product(weightings.items(), methods.items()):
        score = method(w)
        order = [CANDIDATES[i] for i in np.argsort(-score, kind="stable")]
        tau = kendalltau(-reference, -score).statistic
        rows.append({"weights": wname, "method": mname, "ranking": order,
                     "scores": dict(zip(CANDIDATES, map(float, score))), "kendall_tau": float(tau)})
        print(f"{wname:8s} {mname:13s} tau {tau:+.2f}  " + " > ".join(order))

    print("\nWeights:")
    for wname, w in weightings.items():
        print(f"  {wname:8s} " + ", ".join(f"{c} {v:.3f}" for c, v in zip(criteria, w)))

    with open(METHOD_AGREEMENT, "w") as fh:
        json.dump({"criteria": criteria,
                   "weights": {k: dict(zip(criteria, map(float, v))) for k, v in weightings.items()},
                   "rankings": rows}, fh, indent=1)
    print(f"\nSaved to {METHOD_AGREEMENT}")


if __name__ == "__main__":
    main()
