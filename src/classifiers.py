
import numpy as np
from scipy.stats import shapiro
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = [0, 42, 123, 456, 1337]

RF_N_EST = 150
RF_DEPTH = 12
RF_MAX_FEATURES = "sqrt"
RF_CRITERION = "gini"

LR_C = 1.0

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
SHAPIRO_ALPHA = 0.05
GRID_VAL_FRACTION = 0.2
GRID_SEED = 0

RF_PARAM_GRID = {
    "n_estimators": [100, 150, 200],
    "max_depth": [8, 12, 16],
}

LR_PARAM_GRID = {
    "C": [0.1, 1.0, 10.0]
}


def _fit_preprocessor(X_fit, median_only=False):
    X = np.asarray(X_fit, dtype=float).copy()

    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X_fit must be a non-empty 2-D array.")

    medians = np.empty(X.shape[1], dtype=float)

    for j in range(X.shape[1]):
        finite = X[:, j][np.isfinite(X[:, j])]

        medians[j] = (
            float(np.median(finite))
            if len(finite) else 0.0
        )

        X[~np.isfinite(X[:, j]), j] = medians[j]

    log_mask = np.zeros(X.shape[1], dtype=bool)

    if median_only:
        mean = np.zeros(X.shape[1], dtype=float)
        scale = np.ones(X.shape[1], dtype=float)

    else:
        for j in range(X.shape[1]):
            col = X[:, j]

            if len(col) >= 3 and np.min(col) >= 0:
                sample = col[:min(len(col), 5000)]

                if np.ptp(sample) > 0:
                    _, p_sw = shapiro(sample)
                    log_mask[j] = bool(p_sw < SHAPIRO_ALPHA)

            if log_mask[j]:
                X[:, j] = np.log1p(np.clip(col, 0, None))

        mean = np.mean(X, axis=0)
        scale = np.std(X, axis=0)
        scale = np.where(scale < 1e-10, 1.0, scale)

    return {
        "medians": medians,
        "log_mask": log_mask,
        "mean": mean,
        "scale": scale,
    }


def _apply_preprocessor(X, state):
    X = np.asarray(X, dtype=float).copy()

    if X.ndim != 2:
        raise ValueError("X must be a 2-D array.")

    if X.shape[1] != len(state["medians"]):
        raise ValueError(
            "Feature dimension does not match fitted preprocessor."
        )

    for j, fill in enumerate(state["medians"]):
        X[~np.isfinite(X[:, j]), j] = fill

    mask = state["log_mask"]

    if np.any(mask):
        X[:, mask] = np.log1p(
            np.clip(X[:, mask], 0, None)
        )

    return (X - state["mean"]) / state["scale"]


def _preprocess(
    X_tr,
    X_te,
    y_tr=None,
    median_only=False
):
    state = _fit_preprocessor(
        X_tr,
        median_only=median_only
    )

    return (
        _apply_preprocessor(X_tr, state),
        _apply_preprocessor(X_te, state),
    )


def _fold(
    df_tr,
    df_te,
    cols,
    fold_seed=None,
    median_only=False
):
    X_tr = df_tr[cols].values.astype(float)
    y_tr = df_tr["label"].values

    X_te = df_te[cols].values.astype(float)
    y_te = df_te["label"].values

    if set(np.unique(y_tr)) != {0, 1}:
        raise ValueError(
            "Training partition must contain both binary classes."
        )

    if set(np.unique(y_te)) != {0, 1}:
        raise ValueError(
            "Test partition must contain both binary classes."
        )

    X_tr, X_te = _preprocess(
        X_tr,
        X_te,
        y_tr,
        median_only=median_only
    )

    seed = fold_seed if fold_seed is not None else SEEDS[0]
    rng = np.random.default_rng(seed)

    n = min(
        np.sum(y_tr == 0),
        np.sum(y_tr == 1)
    )

    i0 = rng.choice(
        np.where(y_tr == 0)[0],
        n,
        replace=False
    )

    i1 = rng.choice(
        np.where(y_tr == 1)[0],
        n,
        replace=False
    )

    idx = np.sort(np.concatenate([i0, i1]))

    return X_tr[idx], y_tr[idx], X_te, y_te


def _rf(
    seed,
    n_estimators=RF_N_EST,
    max_depth=RF_DEPTH
):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=RF_MAX_FEATURES,
        criterion=RF_CRITERION,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def _lr(seed, C=LR_C):
    return Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            C=C,
            penalty="l2",
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed,
        )),
    ])


def _eer(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)

    if (
        set(np.unique(y_true)) != {0, 1}
        or not np.all(np.isfinite(y_score))
    ):
        return np.nan, np.nan

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_score,
        pos_label=1
    )

    fnr = 1.0 - tpr
    diff = fpr - fnr

    sc = np.where(np.diff(np.sign(diff)))[0]

    if len(sc) == 0:
        i = int(np.argmin(np.abs(diff)))
        threshold = thresholds[i]

        if not np.isfinite(threshold):
            threshold = np.max(y_score)

        return (
            float((fpr[i] + fnr[i]) / 2),
            float(threshold)
        )

    i = sc[0]
    d0, d1 = diff[i], diff[i + 1]

    if abs(d1 - d0) < 1e-12:
        a = 0.0
    else:
        a = d0 / (d0 - d1)

    eer = fpr[i] + a * (fpr[i + 1] - fpr[i])

    t0 = thresholds[i]
    t1 = thresholds[i + 1]

    if np.isfinite(t0) and np.isfinite(t1):
        threshold = t0 + a * (t1 - t0)
    else:
        threshold = (
            t1 if np.isfinite(t1)
            else np.max(y_score)
        )

    return float(eer), float(threshold)


def rf_grid_search(
    X_tr,
    y_tr,
    seed=GRID_SEED,
    param_grid=None,
    val_fraction=GRID_VAL_FRACTION
):
    param_grid = (
        RF_PARAM_GRID
        if param_grid is None else param_grid
    )

    X_g, X_v, y_g, y_v = train_test_split(
        X_tr,
        y_tr,
        test_size=val_fraction,
        random_state=seed,
        stratify=y_tr,
    )

    best_params = None
    best_auc = -np.inf

    for n_est in param_grid["n_estimators"]:

        for depth in param_grid["max_depth"]:

            clf = _rf(
                seed,
                n_estimators=n_est,
                max_depth=depth
            )

            clf.fit(X_g, y_g)

            yp = clf.predict_proba(X_v)[:, 1]
            auc = roc_auc_score(y_v, yp)

            if auc > best_auc + 1e-6:

                best_auc = auc

                best_params = {
                    "n_estimators": n_est,
                    "max_depth": depth
                }

            elif abs(auc - best_auc) <= 1e-6:

                if n_est == RF_N_EST and depth == RF_DEPTH:

                    best_params = {
                        "n_estimators": n_est,
                        "max_depth": depth
                    }

    if best_params is None:
        raise ValueError(
            "No valid Random Forest configuration."
        )

    return best_params


def lr_grid_search(
    X_tr,
    y_tr,
    seed=GRID_SEED,
    param_grid=None,
    val_fraction=GRID_VAL_FRACTION
):
    param_grid = (
        LR_PARAM_GRID
        if param_grid is None else param_grid
    )

    X_g, X_v, y_g, y_v = train_test_split(
        X_tr,
        y_tr,
        test_size=val_fraction,
        random_state=seed,
        stratify=y_tr,
    )

    best_params = None
    best_auc = -np.inf

    for C in param_grid["C"]:

        clf = _lr(seed, C=C)
        clf.fit(X_g, y_g)

        yp = clf.predict_proba(X_v)[:, 1]
        auc = roc_auc_score(y_v, yp)

        if auc > best_auc + 1e-6:

            best_auc = auc
            best_params = {"C": C}

    if best_params is None:
        raise ValueError(
            "No valid logistic regression configuration."
        )

    return best_params


def _multiseed(
    X_tr,
    y_tr,
    X_te,
    y_te,
    lr_only=False,
    grid_search=True
):
    if grid_search:

        params = (
            lr_grid_search(X_tr, y_tr, GRID_SEED)
            if lr_only
            else rf_grid_search(X_tr, y_tr, GRID_SEED)
        )

    else:

        params = {"C": LR_C} if lr_only else {
            "n_estimators": RF_N_EST,
            "max_depth": RF_DEPTH,
        }

    seed_metrics = []

    for seed in SEEDS:

        clf = (
            _lr(seed, **params)
            if lr_only
            else _rf(seed, **params)
        )

        clf.fit(X_tr, y_tr)

        yp = clf.predict_proba(X_te)[:, 1]
        yb = (yp >= 0.5).astype(int)

        seed_metrics.append({
            "seed": int(seed),
            "auc": float(roc_auc_score(y_te, yp)),
            "eer": float(_eer(y_te, yp)[0]),
            "balanced_acc": float(
                balanced_accuracy_score(y_te, yb)
            ),
            "f1": float(
                f1_score(y_te, yb, zero_division=0)
            ),
        })

    aucs = np.asarray(
        [m["auc"] for m in seed_metrics],
        dtype=float
    )

    return {
        "auc": float(np.mean(aucs)),
        "auc_seed_sd": float(np.std(aucs, ddof=0)),
        "ci_lo": np.nan,
        "ci_hi": np.nan,
        "eer": float(np.mean(
            [m["eer"] for m in seed_metrics]
        )),
        "balanced_acc": float(np.mean(
            [m["balanced_acc"] for m in seed_metrics]
        )),
        "f1": float(np.mean(
            [m["f1"] for m in seed_metrics]
        )),
        "best_params": params,
        "seed_metrics": seed_metrics,
    }


def _bootstrap_heldout_auc(heldout_aucs):

    values = np.asarray(
        heldout_aucs,
        dtype=float
    )

    if values.ndim != 1:
        raise ValueError(
            "Expected one mean AUC per held-out unit."
        )

    if (
        values.size < 2
        or not np.all(np.isfinite(values))
    ):
        return np.nan, np.nan

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    boot = rng.choice(
        values,
        size=(N_BOOTSTRAP, len(values)),
        replace=True,
    ).mean(axis=1)

    lo, hi = np.percentile(
        boot, [2.5, 97.5]
    )

    return float(lo), float(hi)


def _summarize_protocol_auc(auc_by_unit_seed):

    matrix = np.asarray(
        auc_by_unit_seed,
        dtype=float
    )

    if (
        matrix.ndim != 2
        or matrix.shape[1] != len(SEEDS)
    ):
        raise ValueError(
            "Expected held-out units by five classifier seeds."
        )

    if (
        matrix.shape[0] == 0
        or not np.all(np.isfinite(matrix))
    ):
        raise ValueError(
            "Incomplete held-out AUC results."
        )

    unit_means = matrix.mean(axis=1)
    seed_means = matrix.mean(axis=0)

    ci_lo, ci_hi = _bootstrap_heldout_auc(
        unit_means
    )

    result = {
        "auc": float(unit_means.mean()),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "auc_seed_sd": float(
            np.std(seed_means, ddof=0)
        ),
        "n_held_out": int(matrix.shape[0]),
    }

    for seed, auc in zip(SEEDS, seed_means):

        result[f"macro_auc_seed_{seed}"] = float(auc)

    return result
