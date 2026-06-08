#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Football Analytics - FINAL analysis pipeline (analysis only; no manuscript / writing code).

Reproduces every analytical result of the final manuscript version:

  1. Two PCA-derived indices (PC1_Offensive, PC1_Defensive), leakage-controlled:
     median imputation, StandardScaler and PCA(n_components=0.95) are fitted on the
     TRAINING partition only and applied unchanged to the test partition.
  2. Non-circular supervised modeling: the index-defining variables (and their base
     and per-90 equivalents) are excluded from the predictor set of each model.
  3. Player-grouped 80/20 hold-out split (no player appears in both partitions)
     -> Table 1: R2 / MAE / RMSE for eight regressors, per domain.
  4. Repeated player-grouped k-fold cross-validation (default 5 folds x 2 repeats)
     -> R2 mean +/- SD per model and domain.
  5. SHAP feature importance for the RandomForest reference model (offensive and
     defensive) -> the rankings behind Figures 3 and 5; optional bar, beeswarm and
     waterfall figures at 600 DPI.
  6. PCA explained variance and PC1 loadings.

Eligibility filter: only player-league records with > 450 minutes are modeled
(this reduces the 2,689-record dataset to 1,624 records / ~1,620 unique players).

VERIFIED REPRODUCTION (seed = 42, --min_minutes 450):
  Hold-out   : RandomForest R2 = 0.913 (off) / 0.927 (def); Ridge 0.933 / 0.942.
  5x2 CV     : RandomForest R2 = 0.905 +/- 0.008 (off) / 0.918 +/- 0.010 (def).
  SHAP top   : offensive = touches in attacking third; defensive = tackles won.
  PCA PC1 var: 48.6% (off) / 58.3% (def).

Requirements: numpy, pandas, scikit-learn, openpyxl, shap, matplotlib
    pip install numpy pandas scikit-learn openpyxl shap matplotlib

Usage:
    python final_analysis.py --input "Player_performance_5_ligas.xlsx" --outdir results
    python final_analysis.py --input data.xlsx --outdir results --no_figures
    python final_analysis.py --input data.xlsx --kfold_repeats 0          # skip CV
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

# =============================================================================
# Configuration
# =============================================================================
# Variables that define the OFFENSIVE PCA index (per-90 forms created on the fly).
OFFENSIVE_PCA_VARS = [
    "Goals_p90", "Shots_p90", "SoT_p90", "G/Sh", "G/SoT",
    "Assists_p90", "xA_p90", "xG_p90",
    "PasAss_p90", "PPA_p90", "CrsPA_p90", "PasProg_p90",
    "SCA_p90", "GCA_p90", "CarProg_p90", "RecProg_p90",
]
# Variables that define the DEFENSIVE PCA index.
DEFENSIVE_PCA_VARS = [
    "Tkl_p90", "Int_p90", "Blocks_p90", "Clr_p90", "Tkl+Int_p90",
    "TklW_p90", "Press_p90", "PressSucc_p90",
    "TklDef3rd", "TklMid3rd", "TklAtt3rd",
]
# Counting columns turned into per-90 rates (value / 90s) when present.
P90_BASE_COLS = [
    "Goals", "Assists", "Shots", "SoT", "PasAss", "PPA", "CrsPA", "PasProg",
    "SCA", "GCA", "CarProg", "RecProg", "Tkl", "Int", "Blocks", "Clr",
    "Tkl+Int", "TklW", "Press", "PressSucc", "Touches", "Crs", "CK",
]
# Columns coerced to numeric on load.
NUMERIC_CANDIDATES = [
    "Age", "Born", "MP", "Starts", "Min", "90s", "Goals", "Shots", "SoT", "SoT%",
    "G/Sh", "G/SoT", "ShoDist", "ShoFK", "ShoPK", "PKatt",
    "PasTotCmp", "PasTotAtt", "PasTotCmp%", "PasTotDist", "PasTotPrgDist",
    "PasShoCmp", "PasShoAtt", "PasShoCmp%", "PasMedCmp", "PasMedAtt", "PasMedCmp%",
    "PasLonCmp", "PasLonAtt", "PasLonCmp%", "Assists", "PasAss", "Pas3rd", "PPA",
    "CrsPA", "PasProg", "PasAtt", "PasLive", "PasDead", "PasFK", "TB", "Sw",
    "PasCrs", "TI", "CK", "CkIn", "CkOut", "CkStr", "PasCmp", "PasOff", "PasBlocks",
    "SCA", "ScaPassLive", "ScaPassDead", "ScaDrib", "ScaSh", "ScaFld", "ScaDef",
    "GCA", "GcaPassLive", "GcaPassDead", "GcaDrib", "GcaSh", "GcaFld", "GcaDef",
    "Tkl", "TklWon", "TklDef3rd", "TklMid3rd", "TklAtt3rd", "TklDri", "TklDriAtt",
    "TklDri%", "TklDriPast", "Blocks", "BlkSh", "BlkPass", "Int", "Tkl+Int", "Clr", "Err",
    "Touches", "TouDefPen", "TouDef3rd", "TouMid3rd", "TouAtt3rd", "TouAttPen",
    "TouLive", "ToAtt", "ToSuc", "ToSuc%", "ToTkl", "ToTkl%",
    "Carries", "CarTotDist", "CarPrgDist", "CarProg", "Car3rd", "CPA", "CarMis", "CarDis",
    "Rec", "RecProg", "CrdY", "CrdR", "2CrdY", "Fls", "Fld", "Off", "Crs", "TklW",
    "PKwon", "PKcon", "OG", "Recov", "AerWon", "AerLost", "AerWon%",
    "xG", "xA", "Press", "PressSucc",
]
IDENTIFIER_COLS = {"Rk", "Player", "Nation", "Squad", "Born", "Matches", "URL", "Link"}
BASE_CONTEXT_NUMERIC = ["Age", "Min", "90s", "MP", "Starts"]
BASE_CONTEXT_CATEGORICAL = ["Pos_Simple", "Comp"]

TASKS = [
    ("offensive", "PC1_Offensive", OFFENSIVE_PCA_VARS),
    ("defensive", "PC1_Defensive", DEFENSIVE_PCA_VARS),
]
MODEL_ORDER = ["Ridge", "LinearRegression", "RandomForest", "SVR",
               "DecisionTree", "ElasticNet", "KNeighbors", "Lasso"]

# Readable labels for the SHAP figures.
LABELS = {
    "TouAtt3rd": "Touches in attacking third", "Min": "Minutes played", "90s": "90s played",
    "ScaPassLive": "Shot-creating live passes", "GcaPassLive": "Goal-creating live passes",
    "TouAttPen": "Touches in att. penalty area", "TouDefPen": "Touches in def. penalty area",
    "ScaSh": "Shot-creating actions (shots)", "Starts": "Starts", "Touches_p90": "Touches (per 90)",
    "CPA": "Carries into penalty area", "Crs_p90": "Crosses (per 90)", "SoT%": "Shots on target %",
    "ScaDrib": "Shot-creating dribbles", "TouDef3rd": "Touches in defensive third",
    "TklWon": "Tackles won", "TklDri": "Dribblers tackled", "TklDriAtt": "Dribblers challenged",
    "MP": "Matches played", "BlkPass": "Passes blocked", "BlkSh": "Shots blocked",
    "PasProg_p90": "Progressive passes (per 90)", "Rec": "Passes received", "Recov": "Ball recoveries",
    "TouMid3rd": "Touches in middle third", "Fls": "Fouls committed", "TklW_p90": "Tackles won (per 90)",
    "TB": "Through balls", "Clr": "Clearances", "Off": "Offsides", "Int": "Interceptions",
    "TklDef3rd": "Tackles in defensive third",
}

# Illustrative players for the SHAP waterfall (used only if present in the test split).
WATERFALL_PLAYER = {"offensive": "Musa Barrow", "defensive": "Dani Rodriguez"}


# =============================================================================
# Data loading and feature engineering
# =============================================================================
def load_and_clean(path: str, min_minutes: int) -> pd.DataFrame:
    """Load the Excel file, coerce numerics, apply the >min_minutes eligibility
    filter and build per-90 metrics. No statistic is learned from the full set here."""
    df = pd.read_excel(path, sheet_name=0)

    for col in NUMERIC_CANDIDATES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["Nation", "Pos", "Squad", "Comp"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    required = [c for c in ["Player", "Min", "90s", "Age", "Pos", "Comp"] if c in df.columns]
    df = df.dropna(subset=required).copy()
    if "Min" in df.columns:
        df = df[df["Min"] > min_minutes].copy()
    if "90s" in df.columns:
        df = df[df["90s"] > 0].copy()

    if "Pos" in df.columns:
        df["Pos_Simple"] = df["Pos"].astype(str).str.split(",").str[0].fillna("Unknown")

    if "90s" in df.columns:
        for base in P90_BASE_COLS:
            if base in df.columns:
                new = f"{base}_p90"
                if new not in df.columns:
                    df[new] = np.where(df["90s"] > 0, df[base] / df["90s"], np.nan)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df.reset_index(drop=True)


def _exact_exclusions(pca_vars, all_cols):
    """The PCA-defining variables plus their base / per-90 equivalents."""
    ex = set()
    for v in pca_vars:
        ex.add(v)
        base = v[:-4] if v.endswith("_p90") else v
        ex.add(base)
        ex.add(f"{base}_p90")
    return ex & set(all_cols)


def fit_pca_target(df_train, df_test, pca_vars, target_name):
    """Build PC1 as the supervised target. The PCA (with imputer+scaler) is fitted
    on the TRAIN partition only, then applied to TEST -> no leakage."""
    available = [c for c in pca_vars if c in df_train.columns]
    if len(available) < 2:
        raise ValueError(f"Not enough PCA variables for {target_name}: {available}")

    pca_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
    ])
    train_scores = pca_pipe.fit_transform(df_train[available])
    test_scores = pca_pipe.transform(df_test[available])

    pca = pca_pipe.named_steps["pca"]
    loadings = pd.Series(pca.components_[0], index=available)
    # Orient so that higher score = more of the domain.
    if loadings.sum() < 0:
        loadings = -loadings
        train_scores[:, 0] = -train_scores[:, 0]
        test_scores[:, 0] = -test_scores[:, 0]

    info = {
        "target": target_name,
        "pca_vars_available": available,
        "n_components_95": int(pca.n_components_),
        "pc1_explained_variance_ratio": float(pca.explained_variance_ratio_[0]),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pc1_loadings": loadings.sort_values(ascending=False).to_dict(),
    }
    return (pd.Series(train_scores[:, 0], index=df_train.index, name=target_name),
            pd.Series(test_scores[:, 0], index=df_test.index, name=target_name),
            info)


def build_predictors(df, pca_vars_available):
    """Non-circular predictor list: everything except identifiers, the PC targets and
    the exact index-defining variables (base/p90). Near-empty columns (<60%) dropped."""
    all_cols = list(df.columns)
    exclusions = set(IDENTIFIER_COLS) | {"PC1_Offensive", "PC1_Defensive"}
    exclusions |= _exact_exclusions(pca_vars_available, all_cols)

    predictors = []
    for c in all_cols:
        if c in exclusions:
            continue
        if c in BASE_CONTEXT_CATEGORICAL:
            predictors.append(c)
        elif pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().mean() >= 0.60:
            predictors.append(c)
    for c in BASE_CONTEXT_NUMERIC + BASE_CONTEXT_CATEGORICAL:
        if c in df.columns and c not in exclusions and c not in predictors:
            predictors.append(c)

    overlap = set(pca_vars_available) & set(predictors)
    assert not overlap, f"Circularity detected: {overlap}"
    return sorted(predictors)


def make_preprocessor(X):
    """Median-impute + standardize numerics; constant-impute + one-hot categoricals."""
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    transformers = []
    if num:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())]), num))
    if cat:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_models(rf_estimators=200):
    """The eight regressors with fixed, pre-specified hyperparameters (seed 42)."""
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=RANDOM_STATE),
        "Lasso": Lasso(random_state=RANDOM_STATE, max_iter=5000),
        "ElasticNet": ElasticNet(random_state=RANDOM_STATE, max_iter=5000),
        "KNeighbors": KNeighborsRegressor(),
        "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=10, min_samples_split=10),
        "SVR": SVR(),
        "RandomForest": RandomForestRegressor(
            n_estimators=rf_estimators, random_state=RANDOM_STATE,
            n_jobs=-1, max_depth=10, min_samples_split=10),
    }


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


# =============================================================================
# Analyses
# =============================================================================
def player_grouped_split(df, test_size=0.20):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    return next(splitter.split(df, groups=df["Player"].astype(str).values))


def run_holdout(df, train_idx, test_idx, rf_estimators):
    """Table 1: eight regressors on the player-grouped 80/20 hold-out, per domain."""
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    out = {}
    for name, target, pca_vars in TASKS:
        ytr, yte, info = fit_pca_target(train_df, test_df, pca_vars, target)
        preds = build_predictors(df, info["pca_vars_available"])
        Xtr, Xte = train_df[preds], test_df[preds]
        rows = []
        for mname, model in get_models(rf_estimators).items():
            pipe = Pipeline([("pre", make_preprocessor(Xtr)), ("reg", clone(model))])
            pipe.fit(Xtr, ytr)
            pred = pipe.predict(Xte)
            rows.append({
                "Model": mname,
                "R2": round(float(r2_score(yte, pred)), 3),
                "MAE": round(float(mean_absolute_error(yte, pred)), 3),
                "RMSE": round(_rmse(yte, pred), 3),
            })
        table = (pd.DataFrame(rows)
                 .set_index("Model").loc[MODEL_ORDER].reset_index())
        out[name] = {"info": info, "table": table, "n_predictors": len(preds)}
    return out


def run_cv(df, n_splits, n_repeats, rf_estimators):
    """Repeated player-grouped k-fold CV -> R2 mean +/- SD per model and domain."""
    players = df["Player"].astype(str).values
    uniq = np.array(sorted(set(players)))
    rng = np.random.RandomState(RANDOM_STATE)
    out = {}
    for name, target, pca_vars in TASKS:
        fold_r2 = {}
        for _ in range(n_repeats):
            perm = uniq.copy()
            rng.shuffle(perm)
            folds = np.array_split(perm, n_splits)
            for k in range(n_splits):
                test_players = set(folds[k])
                mask = np.isin(players, list(test_players))
                tri, tei = np.where(~mask)[0], np.where(mask)[0]
                ytr, yte, info = fit_pca_target(df.iloc[tri], df.iloc[tei], pca_vars, target)
                preds = build_predictors(df, info["pca_vars_available"])
                Xtr, Xte = df.iloc[tri][preds], df.iloc[tei][preds]
                pre = make_preprocessor(Xtr)
                for mname, model in get_models(rf_estimators).items():
                    pipe = Pipeline([("pre", clone(pre)), ("reg", clone(model))])
                    pipe.fit(Xtr, ytr)
                    fold_r2.setdefault(mname, []).append(float(r2_score(yte, pipe.predict(Xte))))
        out[name] = {m: {"R2_mean": float(np.mean(v)),
                         "R2_sd": float(np.std(v, ddof=1)),
                         "n_folds": len(v)} for m, v in fold_r2.items()}
    return out


def run_shap(df, train_idx, test_idx, rf_estimators, sample, make_figures, outdir):
    """SHAP feature importance for the RandomForest reference model + optional figures."""
    import shap
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    colors = {"offensive": "#3B6EA5", "defensive": "#9C4A52"}
    summary = {}
    for name, target, pca_vars in TASKS:
        ytr, yte, info = fit_pca_target(train_df, test_df, pca_vars, target)
        preds = build_predictors(df, info["pca_vars_available"])
        Xtr, Xte = train_df[preds], test_df[preds]
        pipe = Pipeline([("pre", make_preprocessor(Xtr)),
                         ("reg", get_models(rf_estimators)["RandomForest"])])
        pipe.fit(Xtr, ytr)
        pre, model = pipe.named_steps["pre"], pipe.named_steps["reg"]
        names = list(pre.get_feature_names_out())
        Xproc = pd.DataFrame(pre.transform(Xte), columns=names, index=Xte.index)
        Xs = Xproc.sample(sample, random_state=RANDOM_STATE) if (sample and len(Xproc) > sample) else Xproc

        explainer = shap.TreeExplainer(model)
        expl = explainer(Xs)
        imp = (pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(expl.values).mean(axis=0)})
               .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
        imp.to_csv(os.path.join(outdir, f"shap_{name}.csv"), index=False)
        summary[name] = imp.head(15).copy()

        if make_figures:
            _shap_bar(imp, os.path.join(outdir, f"fig_{name}_shap_bar.png"),
                      f"Mean |SHAP value|  (impact on {target})", colors[name])
            _shap_beeswarm_waterfall(expl, Xs, model, test_df, name, target, outdir)
    return summary


# =============================================================================
# Figures
# =============================================================================
def _clean(feat):
    return feat.replace("num__", "").replace("cat__", "")


def _label(feat):
    return LABELS.get(_clean(feat), _clean(feat))


def _shap_bar(imp, out, xlabel, color, topn=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.linewidth": 0.8})

    d = imp.head(topn).iloc[::-1]
    labels = [_label(f) for f in d["feature"]]
    vals = d["mean_abs_shap"].values
    aspect = 5722530 / 4814443  # match the manuscript figure proportions
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * aspect))
    ax.barh(range(len(vals)), vals, color=color, edgecolor="white", linewidth=0.6, height=0.72)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels, fontsize=11.5)
    ax.set_xlabel(xlabel, fontsize=12.5, labelpad=8)
    ax.set_xlim(0, max(vals) * 1.16)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.012, i, f"{v:.2f}", va="center", ha="left", fontsize=10.5, color="#222222")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#888888")
    ax.tick_params(length=3, color="#888888")
    ax.xaxis.grid(True, linewidth=0.5, color="#e6e6e6")
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.8)
    fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _shap_beeswarm_waterfall(expl, Xs, model, test_df, name, target, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    expl.feature_names = [_clean(f) for f in Xs.columns]  # tidy display names

    # Beeswarm
    plt.figure()
    shap.plots.beeswarm(expl, max_display=15, show=False)
    plt.title(f"SHAP summary - {name.capitalize()} ({target})  (player-grouped, no leakage)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"fig_{name}_shap_beeswarm.png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close()

    # Waterfall for one illustrative player (named player if in the sample, else top prediction)
    target_player = WATERFALL_PLAYER.get(name)
    idx = None
    if target_player is not None and "Player" in test_df.columns:
        match = [j for j, ix in enumerate(Xs.index)
                 if str(test_df.loc[ix, "Player"]).strip().lower() == target_player.lower()]
        idx = match[0] if match else None
    if idx is None:
        idx = int(np.argmax(model.predict(Xs)))
    row = test_df.loc[Xs.index[idx]]
    who = f"{row.get('Player', '?')} ({row.get('Squad', '?')}, {row.get('Pos_Simple', '?')})"

    plt.figure()
    shap.plots.waterfall(expl[idx], max_display=14, show=False)
    plt.title(f"SHAP waterfall - {name.capitalize()} ({target})\n{who}", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"fig_{name}_shap_waterfall.png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close()


# =============================================================================
# Main
# =============================================================================
def main(args):
    os.makedirs(args.outdir, exist_ok=True)

    df = load_and_clean(args.input, args.min_minutes)
    print(f"Modeling sample after >{args.min_minutes}-minute filter: "
          f"{len(df)} player-league records, {df['Player'].nunique()} unique players.\n")

    train_idx, test_idx = player_grouped_split(df, args.test_size)
    overlap = set(df.iloc[train_idx]["Player"]) & set(df.iloc[test_idx]["Player"])
    assert not overlap, "Player overlap between train and test!"

    summary = {"sample": {"records": int(len(df)), "players": int(df["Player"].nunique())},
               "holdout": {}, "pca": {}, "cv": {}}

    # ---- 1) Hold-out Table 1 + PCA ----
    holdout = run_holdout(df, train_idx, test_idx, args.rf_estimators)
    for name, res in holdout.items():
        res["table"].to_csv(os.path.join(args.outdir, f"table1_holdout_{name}.csv"), index=False)
        (pd.Series(res["info"]["pc1_loadings"], name="PC1_loading")
         .to_csv(os.path.join(args.outdir, f"pca_loadings_{name}.csv")))
        summary["holdout"][name] = res["table"].set_index("Model")["R2"].to_dict()
        summary["pca"][name] = {"pc1_explained_variance_ratio": res["info"]["pc1_explained_variance_ratio"],
                                "n_predictors": res["n_predictors"]}
        print(f"=== Table 1 (player-grouped hold-out) - {name} "
              f"[PC1 explains {res['info']['pc1_explained_variance_ratio']*100:.1f}%] ===")
        print(res["table"].to_string(index=False))
        print()

    # ---- 2) Repeated player-grouped k-fold CV ----
    if args.kfold_repeats > 0:
        cv = run_cv(df, args.kfold_splits, args.kfold_repeats, args.rf_estimators)
        rows = []
        for name, models in cv.items():
            for m, st in models.items():
                rows.append({"Task": name, "Model": m, **st})
        pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "cv_results.csv"), index=False)
        summary["cv"] = cv
        print(f"=== Repeated player-grouped {args.kfold_splits}-fold x {args.kfold_repeats} CV "
              f"(R2 mean +/- SD) ===")
        for m in MODEL_ORDER:
            o, d = cv["offensive"][m], cv["defensive"][m]
            print(f"{m:17s} offensive {o['R2_mean']:.3f} +/- {o['R2_sd']:.3f} | "
                  f"defensive {d['R2_mean']:.3f} +/- {d['R2_sd']:.3f}")
        print()
    else:
        print("Cross-validation skipped (--kfold_repeats 0).\n")

    # ---- 3) SHAP importance (+ figures) for the RandomForest reference model ----
    shap_summary = run_shap(df, train_idx, test_idx, args.rf_estimators,
                            args.shap_sample, not args.no_figures, args.outdir)
    for name, imp in shap_summary.items():
        print(f"=== SHAP importance (RandomForest, non-circular) - {name} : top 10 ===")
        view = imp.head(10).copy()
        view["feature"] = view["feature"].map(_label)
        print(view.to_string(index=False))
        print()

    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"All results written to: {os.path.abspath(args.outdir)}")


def parse_args():
    p = argparse.ArgumentParser(description="Final football-analytics analysis pipeline (analysis only).")
    p.add_argument("--input", default="Player_performance_5_ligas.xlsx", help="Path to the input Excel file.")
    p.add_argument("--outdir", default="results_final", help="Output directory.")
    p.add_argument("--min_minutes", type=int, default=450, help="Minimum minutes played to be eligible.")
    p.add_argument("--test_size", type=float, default=0.20, help="Hold-out test proportion.")
    p.add_argument("--rf_estimators", type=int, default=200, help="RandomForest n_estimators.")
    p.add_argument("--kfold_splits", type=int, default=5, help="k-fold: number of folds (0<).")
    p.add_argument("--kfold_repeats", type=int, default=2, help="k-fold: number of repeats (0 = skip CV).")
    p.add_argument("--shap_sample", type=int, default=120, help="Test rows used for SHAP (0 = all).")
    p.add_argument("--no_figures", action="store_true", help="Do not generate SHAP figures.")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
