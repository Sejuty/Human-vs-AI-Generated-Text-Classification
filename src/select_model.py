"""Ranks the benchmarked models with TOPSIS and fuzzy TOPSIS, stress-tests the
ranking, and records which one to deploy."""

import json

import matplotlib
matplotlib.use("Agg")  # no display in a terminal session
import matplotlib.pyplot as plt
import numpy as np

import weights as weighting
from fuzzify import fuzzy_directions, fuzzy_labels
from metrics import format_table
from topsis import (find_ties, first_place_shares, fuzzy_topsis, pareto_front,
                    sensitivity_analysis, topsis)

from paths import DECISION_MATRIX, FIGURES_DIR, SELECTED_JSON, ensure_dirs

QUALITY_CRITERIA = ["sensitivity", "false_accusation_rate", "faithfulness", "stability"]
EXPLANATION_CRITERIA = ["faithfulness", "stability"]


def load_payload(path=DECISION_MATRIX):
    with open(path) as fh:
        return json.load(fh)


def matrices(payload, names, criteria):
    """Crisp and fuzzy decision matrices for `names` over `criteria`."""
    models = payload["models"]
    crisp = np.array([[models[n]["crisp"][c] for c in criteria] for n in names], dtype=float)
    fuzzy = np.array([[models[n]["tfn"][c] for c in criteria] for n in names], dtype=float)
    return crisp, fuzzy


def directions_for(payload, criteria):
    known = dict(zip(payload["criteria"], payload["directions"]))
    known.setdefault("content_share", "benefit")
    return [known[c] for c in criteria]


def rank_both(payload, names, criteria, ideals="computed", normalisation="vector"):
    """(crisp result, fuzzy result) at the stated weights."""
    crisp, fuzzy = matrices(payload, names, criteria)
    cr = topsis(crisp, weighting.crisp_weights(criteria),
                directions_for(payload, criteria), normalisation)
    fz = fuzzy_topsis(fuzzy, weighting.fuzzy_weights(criteria),
                      fuzzy_directions(criteria), ideals=ideals)
    return cr, fz


def order(names, result):
    return [names[i] for i in result["ranking"]]


def print_matrix(title, names, criteria, matrix, fmt="{:.4f}"):
    print(f"\n{title}")
    rows = [[n] + [fmt.format(v) for v in row] for n, row in zip(names, matrix)]
    print(format_table(rows, ["model"] + list(criteria)))


def print_fuzzy_matrix(title, names, criteria, matrix):
    print(f"\n{title}")
    rows = [[n] + [f"({t[0]:.3g}, {t[1]:.3g}, {t[2]:.3g})" for t in row]
            for n, row in zip(names, matrix)]
    print(format_table(rows, ["model"] + list(criteria)))


def print_ranking(title, names, result):
    print(f"\n{title}")
    rows = [[rank, names[idx], f"{result['d_plus'][idx]:.4f}",
             f"{result['d_minus'][idx]:.4f}", f"{result['closeness'][idx]:.4f}"]
            for rank, idx in enumerate(result["ranking"], start=1)]
    print(format_table(rows, ["rank", "model", "d+", "d-", "closeness"]))
    ties = find_ties(result["closeness"])
    for group in ties:
        print(f"\n  Tie: {', '.join(names[i] for i in group)} share a closeness of "
              f"{result['closeness'][group[0]]:.4f}.")
    return ties


def plot_sensitivity(sweep, names, path):
    """Closeness against the quality/cost weight balance, both methods."""
    xs = [row["group_a_weight"] for row in sweep]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

    for ax, key, label in ((axes[0], "crisp_closeness", "TOPSIS"),
                           (axes[1], "fuzzy_closeness", "Fuzzy TOPSIS")):
        if key not in sweep[0]:
            continue
        for i, name in enumerate(names):
            ax.plot(xs, [row[key][i] for row in sweep], label=name, linewidth=2)

        winner_key = "crisp_winner" if key.startswith("crisp") else "fuzzy_winner"
        winners = [row[winner_key] for row in sweep]
        for j in range(1, len(winners)):
            if winners[j] != winners[j - 1]:
                flip = (xs[j] + xs[j - 1]) / 2
                ax.axvline(flip, color="grey", linestyle="--", linewidth=1)
                ax.text(flip, ax.get_ylim()[1], f" {flip:.2f}", rotation=90,
                        va="top", fontsize=8, color="grey")

        ax.set_title(label)
        ax.set_xlabel("weight on quality criteria  (cost takes the remainder)")
        ax.set_ylabel("closeness coefficient")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Sensitivity of the ranking to the quality/cost weight balance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def weight_invariance(payload, names, criteria):
    """Re-rank under several plausible weightings."""
    # Set by the decision maker, in CRITERIA order.
    QUALITY_LED = {
        "sensitivity": 0.20, "false_accusation_rate": 0.25, "latency_ms": 0.08,
        "size_mb": 0.05, "lime_seconds": 0.07, "faithfulness": 0.20, "stability": 0.15,
    }
    crisp, fuzzy = matrices(payload, names, criteria)
    dirs, fdirs = directions_for(payload, criteria), fuzzy_directions(criteria)
    quality_led = np.array([QUALITY_LED[c] for c in criteria])
    schemes = {
        "uniform": (np.ones(len(criteria)), np.ones((len(criteria), 3))),
        "linguistic": (weighting.crisp_weights(criteria), weighting.fuzzy_weights(criteria)),
        "quality-led": (quality_led, np.repeat(quality_led[:, None], 3, axis=1)),
    }
    out = {}
    for label, (cw, fw) in schemes.items():
        out[label] = {"topsis": order(names, topsis(crisp, cw, dirs)),
                      "fuzzy": order(names, fuzzy_topsis(fuzzy, fw, fdirs))}
    return out


def main():
    ensure_dirs()
    payload = load_payload()
    criteria = payload["criteria"]
    names = [n for n, r in payload["models"].items() if not r.get("ablation")]
    ablations = [n for n, r in payload["models"].items() if r.get("ablation")]
    crisp, fuzzy = matrices(payload, names, criteria)
    directions = directions_for(payload, criteria)
    fdirs = fuzzy_directions(criteria)
    crisp_w, fuzzy_w = weighting.crisp_weights(criteria), weighting.fuzzy_weights(criteria)

    print("=" * 74)
    print("MULTI-CRITERIA MODEL SELECTION")
    print("=" * 74)
    if ablations:
        print(f"Excluded from the ranking as ablations: {', '.join(ablations)}")
    print("\nCriterion importance:")
    print(weighting.describe(criteria))
    print_matrix("\nDecision matrix (validation split):", names, criteria, crisp)

    # ---- Crisp TOPSIS -------------------------------------------------
    print("\n" + "=" * 74 + "\nTOPSIS\n" + "=" * 74)
    cr = topsis(crisp, crisp_w, directions)
    print_matrix("\nWeighted normalised matrix:", names, criteria, cr["weighted"])
    print_ranking("Ranking:", names, cr)

    # ---- Fuzzy TOPSIS -------------------------------------------------
    print("\n" + "=" * 74 + "\nFUZZY TOPSIS (TFNs from measurement spread)\n" + "=" * 74)
    print_fuzzy_matrix("Fuzzy decision matrix (l, m, u):", names, fuzzy_labels(criteria), fuzzy)
    fz = fuzzy_topsis(fuzzy, fuzzy_w, fdirs)
    fuzzy_ties = print_ranking("Ranking, computed ideals:", names, fz)
    fz_chen = fuzzy_topsis(fuzzy, fuzzy_w, fdirs, ideals="chen")
    print_ranking("Ranking, Chen's fixed ideals (1,1,1)/(0,0,0):", names, fz_chen)

    crisp_order, fuzzy_order, chen_order = order(names, cr), order(names, fz), order(names, fz_chen)
    print(f"\nTOPSIS:              {' > '.join(crisp_order)}")
    print(f"Fuzzy (computed):    {' > '.join(fuzzy_order)}")
    print(f"Fuzzy (Chen ideals): {' > '.join(chen_order)}")

    # ---- Robustness -----------------------------------------------------
    print("\n" + "=" * 74 + "\nROBUSTNESS\n" + "=" * 74)
    invariance = weight_invariance(payload, names, criteria)
    print(format_table([[k, " > ".join(v["topsis"]), " > ".join(v["fuzzy"])]
                        for k, v in invariance.items()],
                       ["weighting", "TOPSIS", "Fuzzy TOPSIS"]))

    leave_one_out = {}
    for c in criteria:
        kept = [x for x in criteria if x != c]
        a, b = rank_both(payload, names, kept)
        leave_one_out[c] = {"topsis": order(names, a), "fuzzy": order(names, b)}
    print("\nWinner with one criterion removed:")
    print(format_table([[c, v["topsis"][0], v["fuzzy"][0]] for c, v in leave_one_out.items()],
                       ["removed", "TOPSIS", "Fuzzy TOPSIS"]))

    # Content share in place of the two explanation-faithfulness criteria.
    with_content = [c for c in criteria if c not in EXPLANATION_CRITERIA] + ["content_share"]
    a, b = rank_both(payload, names, with_content)
    content_variant = {"topsis": order(names, a), "fuzzy": order(names, b)}
    without_explanations = [c for c in criteria if c not in EXPLANATION_CRITERIA]
    a, b = rank_both(payload, names, without_explanations)
    no_explanation = {"topsis": order(names, a), "fuzzy": order(names, b)}
    print(f"\nContent share instead of faithfulness + stability: "
          f"TOPSIS {content_variant['topsis'][0]}, fuzzy {content_variant['fuzzy'][0]}")
    print(f"No explanation criteria: TOPSIS {no_explanation['topsis'][0]}, "
          f"fuzzy {no_explanation['fuzzy'][0]}")

    # Rank reversal: TOPSIS scores depend on which alternatives are present.
    with_ablation = names + ablations
    a, _ = rank_both(payload, with_ablation, criteria)
    ablation_ranked = {n: float(a["closeness"][i]) for i, n in enumerate(with_ablation)}
    print("\nCrisp closeness with the ablation ranked alongside: " + ", ".join(
        f"{n} {v:.3f}" for n, v in ablation_ranked.items()))

    front = [names[i] for i in pareto_front(crisp, directions)]
    print(f"\nPareto front: {', '.join(front)}")

    at_stated, shares = {}, {}
    for norm in ("vector", "minmax"):
        at_stated[norm] = order(names, topsis(crisp, crisp_w, directions, norm))
        shares[norm] = dict(zip(names, first_place_shares(
            crisp, directions, normalisation=norm).round(4).tolist()))
    print("\nShare of 10,000 random weightings under which each candidate ranks first:")
    print(format_table([[n] + [f"{shares[k][n] * 100:.1f}%" for k in shares] for n in names],
                       ["model"] + [f"{k} TOPSIS" for k in shares]))

    # ---- Sensitivity sweep --------------------------------------------
    quality_idx = [criteria.index(c) for c in QUALITY_CRITERIA]
    cost_idx = [i for i in range(len(criteria)) if i not in quality_idx]
    sweep = sensitivity_analysis(crisp, directions, quality_idx, cost_idx, crisp_w,
                                 steps=101, fuzzy_matrix=fuzzy, fuzzy_weights=fuzzy_w,
                                 fuzzy_directions=fdirs)
    flips = []
    for method, key in (("TOPSIS", "crisp_winner"), ("Fuzzy TOPSIS", "fuzzy_winner")):
        for j in range(1, len(sweep)):
            before, after = sweep[j - 1].get(key), sweep[j].get(key)
            if before is not None and before != after:
                at = (sweep[j]["group_a_weight"] + sweep[j - 1]["group_a_weight"]) / 2
                flips.append((method, at, names[before], names[after]))
                print(f"\n{method}: winner changes from {names[before]} to "
                      f"{names[after]} near a quality weight of {at:.3f}.")
    stated_quality = float(crisp_w[quality_idx].sum())
    print(f"Stated weighting puts {stated_quality:.3f} on quality.")
    fig_path = FIGURES_DIR / "sensitivity.png"
    plot_sensitivity(sweep, names, fig_path)
    print(f"Sensitivity plot written to {fig_path}")

    # ---- Record the decision ------------------------------------------
    selected = crisp_order[0]
    selection = {
        "selected": selected,
        "selected_by": "TOPSIS closeness coefficient",
        "importance": {c: weighting.IMPORTANCE[c][0] for c in criteria},
        "crisp_weights": {c: float(w) for c, w in zip(criteria, crisp_w)},
        "stated_quality_weight": stated_quality,
        "topsis_ranking": crisp_order,
        "fuzzy_ranking": fuzzy_order,
        "fuzzy_chen_ranking": chen_order,
        "topsis_closeness": {n: float(cr["closeness"][i]) for i, n in enumerate(names)},
        "fuzzy_closeness": {n: float(fz["closeness"][i]) for i, n in enumerate(names)},
        "fuzzy_chen_closeness": {n: float(fz_chen["closeness"][i]) for i, n in enumerate(names)},
        "fuzzy_ties": [[names[i] for i in g] for g in fuzzy_ties],
        "rankings_agree": crisp_order == fuzzy_order,
        "weight_invariance": invariance,
        "leave_one_criterion_out": leave_one_out,
        "content_share_variant": content_variant,
        "without_explanation_criteria": no_explanation,
        "closeness_with_ablation": ablation_ranked,
        "pareto_front": front,
        "ranking_by_normalisation": at_stated,
        "first_place_share_random_weights": shares,
        "sensitivity_winner_changes": [
            {"method": m, "quality_weight": at, "from": b, "to": a}
            for m, at, b, a in flips],
    }
    with open(SELECTED_JSON, "w") as fh:
        json.dump(selection, fh, indent=2)

    print("\n" + "=" * 74)
    print(f"SELECTED MODEL: {selected}")
    print("=" * 74)
    print(f"Written to {SELECTED_JSON}")


if __name__ == "__main__":
    main()
