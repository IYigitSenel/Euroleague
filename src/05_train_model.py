"""
MODEL STEP — does workload predict a coming multi-game absence beyond what a
player's *role* already tells us?

Feature sets are nested so each step answers one question:
  role only   : minutes, starter, home, game number in season  (the null model:
                bench players vanish from the lineup for reasons unrelated to load)
  + workload  : trailing 7/14/28-day minutes, games, ACWR, rest days, short rest (<= 2 days)
  + history   : games just missed, absences in the last 365 days

Evaluation is built to avoid fooling ourselves with only a few dozen events:
  - folds are grouped by player (a player never sits in train and test together)
  - 10 reshuffled repeats of 5-fold CV, predictions averaged out-of-fold
  - 95% CIs from a player-level (cluster) bootstrap, paired across feature sets
  - a separate temporal hold-out (train <= 2023, test >= 2024)

Outputs: models/results.json, models/logreg_full.joblib, figures/*.png
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
IN_FILE = ROOT / "data" / "processed" / "model_table.csv"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

ROLE = ["minutes", "is_starter", "is_home", "season_game_no"]
WORKLOAD = ["min_7d", "min_14d", "min_28d", "games_7d", "games_14d", "acwr",
            "days_rest", "short_rest", "season_min_cum"]
HISTORY = ["missed_prev_games", "abs_events_365d"]
FEATURE_SETS = {
    "role only": ROLE,
    "+ workload": ROLE + WORKLOAD,
    "+ history": ROLE + WORKLOAD + HISTORY,
}

REPEATS, FOLDS, N_BOOT = 10, 5, 1000


def make_model(kind: str):
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
        )
    return RandomForestClassifier(
        n_estimators=200, max_depth=4, min_samples_leaf=25,
        class_weight="balanced_subsample", n_jobs=-1, random_state=0,
    )


def oof_predictions(X, y, groups, kind, repeats=REPEATS):
    preds = np.zeros((repeats, len(y)))
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            m = make_model(kind).fit(X.iloc[tr], y[tr])
            preds[r, te] = m.predict_proba(X.iloc[te])[:, 1]
    return preds


def top_decile_capture(y, s):
    k = int(np.ceil(0.1 * len(y)))
    return y[np.argsort(-s)[:k]].sum() / y.sum()


def cluster_bootstrap_auc(y, groups, scores, metric=roc_auc_score):
    """Player-level bootstrap; the same resamples are used for every score set."""
    rng = np.random.default_rng(0)
    ids = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ids}
    out = {name: [] for name in scores}
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_by[g] for g in rng.choice(ids, len(ids), replace=True)])
        if y[idx].sum() in (0, len(idx)):
            continue
        for name, s in scores.items():
            out[name].append(metric(y[idx], s[idx]))
    return {k: np.array(v) for k, v in out.items()}


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(lo), float(hi)


def run_config(data, target, kinds=("logreg", "forest"), sets=FEATURE_SETS, verbose=True):
    y = data[target].astype(int).to_numpy()
    groups = data["Player_ID"].to_numpy()
    res = {"n": int(len(y)), "events": int(y.sum()), "prevalence": float(y.mean()), "models": {}}
    for kind in kinds:
        scores = {}
        res["models"][kind] = {}
        for name, cols in sets.items():
            p = oof_predictions(data[cols], y, groups, kind)
            scores[name] = p.mean(0)
            per_rep_auc = [roc_auc_score(y, r) for r in p]
            res["models"][kind][name] = {
                "auc_mean_over_repeats": float(np.mean(per_rep_auc)),
                "auc_repeat_sd": float(np.std(per_rep_auc)),
                "avg_precision": float(average_precision_score(y, scores[name])),
                "top10pct_event_capture": float(top_decile_capture(y, scores[name])),
            }
        boot = cluster_bootstrap_auc(y, groups, scores)
        base = "role only"
        for name in sets:
            r = res["models"][kind][name]
            r["auc_pooled"] = float(roc_auc_score(y, scores[name]))
            r["auc_ci95"] = ci(boot[name])
            if name != base:
                r["auc_gain_vs_role_ci95"] = ci(boot[name] - boot[base])
                r["auc_gain_vs_role"] = float(r["auc_pooled"] - res["models"][kind][base]["auc_pooled"])
        res["models"][kind]["_scores"] = scores
        if verbose:
            print(f"  [{kind}]")
            for name in sets:
                r = res["models"][kind][name]
                gain = (f" | gain vs role {r['auc_gain_vs_role']:+.3f} "
                        f"[{r['auc_gain_vs_role_ci95'][0]:+.3f}, {r['auc_gain_vs_role_ci95'][1]:+.3f}]"
                        if name != base else "")
                print(f"    {name:11s} AUC {r['auc_pooled']:.3f} "
                      f"[{r['auc_ci95'][0]:.3f}, {r['auc_ci95'][1]:.3f}]  "
                      f"AP {r['avg_precision']:.3f} (base {res['prevalence']:.3f})  "
                      f"top10% captures {r['top10pct_event_capture']:.0%} of events{gain}")
    return res, y


def temporal_holdout(data, target, sets=FEATURE_SETS):
    y = data[target].astype(int).to_numpy()
    train = (data["season"] <= 2023).to_numpy()
    test = ~train
    out = {"train_events": int(y[train].sum()), "test_events": int(y[test].sum()),
           "test_n": int(test.sum()), "auc": {}}
    for name, cols in sets.items():
        m = make_model("logreg").fit(data.loc[train, cols], y[train])
        out["auc"][name] = float(roc_auc_score(y[test], m.predict_proba(data.loc[test, cols])[:, 1]))
    return out


def permutation_sanity_check(data, target, real_auc, cols=None, n_perm=30):
    """Shuffled labels must give AUC ~0.5; much higher would mean the pipeline leaks."""
    y = data[target].astype(int).to_numpy()
    groups = data["Player_ID"].to_numpy()
    cols = cols or FEATURE_SETS["+ history"]
    rng = np.random.default_rng(0)
    aucs = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        p = oof_predictions(data[cols], yp, groups, "logreg", repeats=1)[0]
        aucs.append(roc_auc_score(yp, p))
    aucs = np.array(aucs)
    return {"n_perm": n_perm, "mean_auc": float(aucs.mean()), "sd": float(aucs.std()),
            "max_auc": float(aucs.max()), "frac_ge_role_only_auc": float((aucs >= real_auc).mean())}


def coefficient_plot(data, target, cols=None, tag=""):
    cols = cols or FEATURE_SETS["+ history"]
    y = data[target].astype(int).to_numpy()
    groups = data["Player_ID"].to_numpy()
    final = make_model("logreg").fit(data[cols], y)
    joblib.dump({"model": final, "features": cols, "target": target}, MODELS_DIR / f"logreg_full{tag}.joblib")
    coef = final[-1].coef_[0]

    rng = np.random.default_rng(1)
    ids = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ids}
    boots = []
    for _ in range(300):
        idx = np.concatenate([idx_by[g] for g in rng.choice(ids, len(ids), replace=True)])
        if y[idx].sum() == 0:
            continue
        boots.append(make_model("logreg").fit(data[cols].iloc[idx], y[idx])[-1].coef_[0])
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)

    order = np.argsort(coef)
    fig, ax = plt.subplots(figsize=(7, 5))
    ypos = np.arange(len(cols))
    ax.errorbar(coef[order], ypos, xerr=[coef[order] - lo[order], hi[order] - coef[order]],
                fmt="o", color="#1f77b4", ecolor="#9ab", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels([cols[i] for i in order])
    ax.set_xlabel("standardized logistic coefficient (95% player-bootstrap CI)")
    ax.set_title("Diagnostic only: workload features are collinear (r up to 0.86),\n"
                 "so individual coefficients are unstable", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"coefficients{tag}.png", dpi=150)
    plt.close(fig)
    return {c: {"coef": float(v), "ci95": [float(a), float(b)]} for c, v, a, b in zip(cols, coef, lo, hi)}


def roc_plot(y, scores, fname="roc_oof.png"):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Out-of-fold ROC, logistic regression")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150)
    plt.close(fig)


def main():
    table = pd.read_csv(IN_FILE, parse_dates=["date"])
    labelled = table[table["absence_3"].notna()]
    results = {}

    print("=== MAIN: rotation players (>=10 min), absence >= 3 games ===")
    main_df = labelled[labelled["rotation"] == 1].reset_index(drop=True)
    results["main"], y = run_config(main_df, "absence_3")
    roc_plot(y, results["main"]["models"]["logreg"]["_scores"])
    results["temporal_holdout"] = temporal_holdout(main_df, "absence_3")
    print("\n  temporal hold-out (train<=2023, test>=2024):", results["temporal_holdout"])
    results["permutation_check"] = permutation_sanity_check(
        main_df, "absence_3", results["main"]["models"]["logreg"]["role only"]["auc_pooled"])
    print("  label-shuffle sanity check:", results["permutation_check"])
    results["coefficients"] = coefficient_plot(main_df, "absence_3")

    print("\n=== SENSITIVITY (logistic regression only) ===")
    sens = {
        "all players, absence>=3": (labelled.reset_index(drop=True), "absence_3"),
        "rotation, absence>=5": (labelled[labelled["rotation"] == 1].reset_index(drop=True), "absence_5"),
    }
    for label, (df, tgt) in sens.items():
        print(f"\n{label}")
        results[label], _ = run_config(df, tgt, kinds=("logreg",))

    for cfg in results.values():
        if isinstance(cfg, dict) and "models" in cfg:
            for m in cfg["models"].values():
                m.pop("_scores", None)
    (MODELS_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved models/results.json, models/logreg_full.joblib, figures/roc_oof.png, figures/coefficients.png")


if __name__ == "__main__":
    main()
