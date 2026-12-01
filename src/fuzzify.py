"""Builds the triangular fuzzy numbers (TFNs) that fuzzy TOPSIS ranks, from the
measurement uncertainty of each criterion rather than from hand-set bands.

Each TFN is (lower, typical, upper):
  sensitivity, specificity  95% bootstrap interval over the validation texts
  faithfulness, stability   95% bootstrap interval over the explained texts
  latency                   (min, median, max) of the per-repeat medians
  LIME time                 inter-quartile range and median over texts
  size                      exact, so a degenerate triangle (s, s, s)

The false-accusation rate enters as its complement, specificity, because the
cost normalisation of fuzzy TOPSIS divides by each alternative's value and is
undefined when a lower bound is zero, as it is for a model that falsely
accuses no one in a bootstrap resample. Faithfulness is floored at zero: an
explanation no better than random deletion has no faithfulness to rank."""

import numpy as np

# Criterion -> (how the fuzzy matrix represents it, its direction there).
FUZZY_FORM = {
    "sensitivity": ("sensitivity", "benefit"),
    "false_accusation_rate": ("specificity", "benefit"),
    "latency_ms": ("latency_ms", "cost"),
    "size_mb": ("size_mb", "cost"),
    "lime_seconds": ("lime_seconds", "cost"),
    "faithfulness": ("faithfulness", "benefit"),
    "stability": ("stability", "benefit"),
    "content_share": ("content_share", "benefit"),
    "accuracy": ("accuracy", "benefit"),
}


def _triangle(lo, mid, hi):
    lo, mid, hi = float(lo), float(mid), float(hi)
    # Guard against rounding putting the point estimate outside its interval.
    return (min(lo, mid), mid, max(hi, mid))


def measured_tfn(criterion, crisp, intervals):
    """TFN for one criterion of one model.

    `crisp` is the model's point measurements and `intervals` the spreads
    benchmark.py records (each a (lo, mid, hi) triple)."""
    if criterion == "false_accusation_rate":
        lo, mid, hi = intervals["false_accusation_rate"]
        return _triangle(1.0 - hi, 1.0 - mid, 1.0 - lo)
    if criterion == "size_mb":
        s = crisp["size_mb"]
        return (s, s, s)
    if criterion == "faithfulness":
        lo, mid, hi = intervals["faithfulness"]
        return _triangle(max(lo, 0.0), max(mid, 0.0), max(hi, 0.0))
    if criterion == "content_share":
        c = crisp["content_share"]
        return (c, c, c)
    return _triangle(*intervals[criterion])


def fuzzy_directions(criteria):
    return [FUZZY_FORM[c][1] for c in criteria]


def fuzzy_labels(criteria):
    return [FUZZY_FORM[c][0] for c in criteria]


def fuzzy_matrix(records, names, criteria):
    """(alternatives, criteria, 3) array for fuzzy TOPSIS."""
    return np.array([[measured_tfn(c, records[n]["crisp"], records[n]["intervals"])
                      for c in criteria] for n in names], dtype=float)


def _self_test():
    crisp = {"size_mb": 1.5, "content_share": 40.0}
    intervals = {
        "sensitivity": (0.90, 0.93, 0.96),
        "false_accusation_rate": (0.00, 0.04, 0.08),
        "latency_ms": (1.1, 1.2, 1.4),
        "lime_seconds": (0.08, 0.09, 0.11),
        "faithfulness": (-0.01, 0.12, 0.20),
        "stability": (0.6, 0.7, 0.8),
    }
    criteria = ["sensitivity", "false_accusation_rate", "latency_ms", "size_mb",
                "lime_seconds", "faithfulness", "stability"]
    tfns = [measured_tfn(c, crisp, intervals) for c in criteria]

    for c, (l, m, u) in zip(criteria, tfns):
        assert l <= m <= u, f"{c}: invalid TFN {(l, m, u)}"
    print("TFN validity         l <= m <= u for every criterion            ok")

    assert np.allclose(tfns[1], (0.92, 0.96, 1.00)), tfns[1]
    print("specificity          FAR (0, .04, .08) -> (0.92, 0.96, 1.00)    ok")

    assert tfns[3] == (1.5, 1.5, 1.5)
    print("size                 exact value -> degenerate triangle         ok")

    assert tfns[5] == (0.0, 0.12, 0.20), tfns[5]
    print("faithfulness         negative lower bound floored at 0          ok")

    assert _triangle(0.5, 0.4, 0.6) == (0.4, 0.4, 0.6)
    print("ordering guard       point outside interval is absorbed         ok")

    # No cost column of the fuzzy matrix may have a zero lower bound, or
    # the cost normalisation divides by zero.
    for c, (l, _, _) in zip(criteria, tfns):
        if FUZZY_FORM[c][1] == "cost":
            assert l > 0, f"{c}: zero lower bound on a cost criterion"
    print("cost columns         all lower bounds positive                  ok")

    print("\nAll fuzzify.py self-tests passed.")


if __name__ == "__main__":
    _self_test()
