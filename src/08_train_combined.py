"""
COMBINED MODEL STEP — does adding domestic (BSL) load change the answer?

Same labels and sample for every row of the table, so differences come only from
the features:
  role only                 : minutes, starter, home, domestic flag, game number
  + workload (EuroLeague)   : load computed from EuroLeague games alone (what 05 saw)
  + workload (all comps)    : load from EuroLeague + BSL, incl. rest days and short rest
  + history (all comps)     : games just missed, absences in the last 365 days

The key comparison is "all comps" vs "EuroLeague only", paired across player-level
bootstrap resamples. Reuses the evaluation code of 05 (grouped CV, bootstrap CIs,
temporal hold-out, label-shuffle check).

Outputs: models/results_combined.json, figures/roc_combined.png, figures/coefficients_combined.png
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent


def load_sibling(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m5 = load_sibling("train_model", "05_train_model.py")

IN_FILE = m5.ROOT / "data" / "processed" / "model_table_combined.csv"

ROLE = ["minutes", "is_starter", "is_home", "is_domestic", "season_game_no"]
WORKLOAD_EL = ["min_7d_el", "min_14d_el", "min_28d_el", "games_7d_el", "games_14d_el",
               "acwr_el", "days_rest_el", "short_rest_el", "season_min_cum_el"]
WORKLOAD_ALL = ["min_7d", "min_14d", "min_28d", "games_7d", "games_14d", "acwr",
                "days_rest", "short_rest", "season_min_cum"]  # no back-to-backs exist, even with BSL
HISTORY = ["missed_prev_games", "abs_events_365d"]
SETS = {
    "role only": ROLE,
    "+ workload (EuroLeague)": ROLE + WORKLOAD_EL,
    "+ workload (all comps)": ROLE + WORKLOAD_ALL,
    "+ history (all comps)": ROLE + WORKLOAD_ALL + HISTORY,
}


def temporal_ap_gain(df, target, kind, base="role only", new="+ workload (all comps)"):
    """Replication check for the AP gain: train on seasons <= 2023, score seasons >= 2024."""
    y = df[target].astype(int).to_numpy()
    train = (df["season"] <= 2023).to_numpy()
    test = ~train
    sc = {}
    for name in (base, new):
        model = m5.make_model(kind).fit(df.loc[train, SETS[name]], y[train])
        sc[name] = model.predict_proba(df.loc[test, SETS[name]])[:, 1]
    yt, g = y[test], df.loc[test, "Player_ID"].to_numpy()
    boot = m5.cluster_bootstrap_auc(yt, g, sc, metric=m5.average_precision_score)
    lo, hi = m5.ci(boot[new] - boot[base])
    ap_b, ap_n = (m5.average_precision_score(yt, sc[base]), m5.average_precision_score(yt, sc[new]))
    return {"test_events": int(yt.sum()), "ap_role": float(ap_b), "ap_workload": float(ap_n),
            "gain": float(ap_n - ap_b), "ci95": [lo, hi]}


def main():
    table = pd.read_csv(IN_FILE, parse_dates=["date"])
    labelled = table[table["absence_3"].notna()]
    results = {}

    print("=== MAIN: rotation players (>=10 min), absence >= 3 combined-calendar games ===")
    main_df = labelled[labelled["rotation"] == 1].reset_index(drop=True)
    res, y = m5.run_config(main_df, "absence_3", sets=SETS)
    results["main"] = res

    # paired: does domestic load add anything over EuroLeague-only load?
    scores = res["models"]["logreg"]["_scores"]
    boot = m5.cluster_bootstrap_auc(y, main_df["Player_ID"].to_numpy(), scores)
    diff = boot["+ workload (all comps)"] - boot["+ workload (EuroLeague)"]
    lo, hi = m5.ci(diff)
    results["all_vs_el_gain"] = {
        "auc_gain": float(res["models"]["logreg"]["+ workload (all comps)"]["auc_pooled"]
                          - res["models"]["logreg"]["+ workload (EuroLeague)"]["auc_pooled"]),
        "ci95": [lo, hi]}
    print(f"\n  all comps vs EuroLeague-only workload (logreg): gain "
          f"{results['all_vs_el_gain']['auc_gain']:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # AP can rise while AUC stays flat (signal only at the very top of the ranking),
    # so give it the same paired player-level bootstrap before reading anything into it.
    results["ap_gain_all_comps_vs_role"] = {}
    for kind in ("logreg", "forest"):
        sc = res["models"][kind]["_scores"]
        bap = m5.cluster_bootstrap_auc(y, main_df["Player_ID"].to_numpy(), sc,
                                       metric=m5.average_precision_score)
        d = bap["+ workload (all comps)"] - bap["role only"]
        ap = res["models"][kind]
        gain = ap["+ workload (all comps)"]["avg_precision"] - ap["role only"]["avg_precision"]
        lo_ap, hi_ap = m5.ci(d)
        results["ap_gain_all_comps_vs_role"][kind] = {"gain": float(gain), "ci95": [lo_ap, hi_ap]}
        print(f"  AP gain, all-comps workload vs role only ({kind}): {gain:+.3f} [{lo_ap:+.3f}, {hi_ap:+.3f}]")

    results["temporal_ap_gain"] = {}
    for kind in ("logreg", "forest"):
        t = temporal_ap_gain(main_df, "absence_3", kind)
        results["temporal_ap_gain"][kind] = t
        print(f"  temporal hold-out AP gain ({kind}, {t['test_events']} test events): "
              f"{t['ap_role']:.3f} -> {t['ap_workload']:.3f}, gain {t['gain']:+.3f} "
              f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]")

    m5.roc_plot(y, scores, fname="roc_combined.png")
    results["temporal_holdout"] = m5.temporal_holdout(main_df, "absence_3", sets=SETS)
    print("  temporal hold-out:", results["temporal_holdout"])
    results["permutation_check"] = m5.permutation_sanity_check(
        main_df, "absence_3", res["models"]["logreg"]["role only"]["auc_pooled"],
        cols=SETS["+ history (all comps)"])
    print("  label-shuffle check:", results["permutation_check"])
    results["coefficients"] = m5.coefficient_plot(
        main_df, "absence_3", cols=SETS["+ history (all comps)"], tag="_combined")

    print("\n=== SENSITIVITY (logistic regression only) ===")
    sens = {
        "all players, absence>=3": (labelled.reset_index(drop=True), "absence_3"),
        "rotation, absence>=5": (main_df, "absence_5"),
    }
    for label, (df, tgt) in sens.items():
        print(f"\n{label}")
        results[label], _ = m5.run_config(df, tgt, kinds=("logreg",), sets=SETS)

    for cfg in results.values():
        if isinstance(cfg, dict) and "models" in cfg:
            for mdl in cfg["models"].values():
                mdl.pop("_scores", None)
    (m5.MODELS_DIR / "results_combined.json").write_text(json.dumps(results, indent=2))
    print("\nSaved models/results_combined.json, figures/roc_combined.png, figures/coefficients_combined.png")


if __name__ == "__main__":
    main()
