
import hashlib
import json
from itertools import islice, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from .classifiers import (
    SEEDS,
    _fold,
    _rf,
    _multiseed,
    _eer,
    _fit_preprocessor,
    _apply_preprocessor,
    _summarize_protocol_auc,
)

from .common import _stable_seed, cprint, get_logger

from .stats_geometry import (
    _cohen,
    _hellinger,
    _srh_fake,
    _srh_classwise,
    _interaction_test,
    bh_correct_interactions,
)

try:
    import shap as shap_lib
except ImportError:
    shap_lib = None

logger = get_logger("pipeline")

ALPHA = 0.05
MIN_SAMPLES_KW = 20
MIN_SAMPLES_GEOMETRY = 5

SHAP_MAX_SAMPLES = 300
SHAP_MIN_STRATUM = 20

CACHE_VERSION = "geometry_diagnostic_2026_v1"


def _table_path(directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def _write_csv(data, path):
    tmp = path.with_name(path.name + ".tmp")
    data.to_csv(tmp, index=False)
    tmp.replace(path)


def _project_pc1(X_fit, X_apply=None):
    X_fit = np.asarray(X_fit, dtype=float)

    X_apply = (
        X_fit if X_apply is None
        else np.asarray(X_apply, dtype=float)
    )

    state = _fit_preprocessor(X_fit)

    Z_fit = _apply_preprocessor(X_fit, state)
    Z_apply = _apply_preprocessor(X_apply, state)

    if Z_fit.shape[1] == 1:

        variance = (
            1.0 if np.var(Z_fit[:, 0]) > 0
            else np.nan
        )

        return Z_apply[:, 0], variance

    pca = PCA(
        n_components=1,
        random_state=SEEDS[0]
    )

    pca.fit(Z_fit)

    return (
        pca.transform(Z_apply).ravel(),
        float(pca.explained_variance_ratio_[0])
    )


def _global_projection(df, cols):

    scores, variance = _project_pc1(
        df[cols].values.astype(float)
    )

    labels = df["label"].values

    d = _cohen(
        scores[labels == 1],
        scores[labels == 0]
    )

    if np.isfinite(d) and d < 0:
        scores = -scores
        d = -d

    return scores, variance, d


def sq1(
    df,
    families,
    tables_dir,
    languages,
    out_name="SQ1_representation_space.csv"
):
    path = _table_path(tables_dir, out_name)

    lb = df["label"].values
    la = df["language"].values

    generator_col = (
        "model_name" if "model_name" in df
        else "generator"
    )

    if generator_col not in df:
        raise ValueError(
            "Missing synthesis-system identifier."
        )

    ge = df[generator_col].astype(str).values

    fake = lb == 1
    systems = pd.unique(ge[fake])
    multi = len(systems) > 1

    records = []

    for fam, cols in families.items():

        X = df[cols].values.astype(float)

        sc, var_global, d_global = _global_projection(
            df, cols
        )

        hbl = {}
        dbl = {}

        for lang in languages:

            mf = fake & (la == lang)
            mr = (lb == 0) & (la == lang)

            if min(mf.sum(), mr.sum()) >= MIN_SAMPLES_GEOMETRY:

                hbl[lang] = _hellinger(
                    sc[mf], sc[mr]
                )

                dbl[lang] = _cohen(
                    sc[mf], sc[mr]
                )

            else:
                hbl[lang] = np.nan
                dbl[lang] = np.nan

        hv = np.asarray(
            list(hbl.values()), dtype=float
        )

        hv = hv[np.isfinite(hv)]

        hm = float(hv.mean()) if len(hv) else np.nan

        hc = (
            float(hv.std() / hm)
            if np.isfinite(hm) and hm > 0
            else np.nan
        )

        dv = np.asarray(
            list(dbl.values()), dtype=float
        )

        valid_d = np.isfinite(dv)

        if multi:

            sc_fake, var_fake = _project_pc1(X[fake])

            sr = _srh_fake(
                sc_fake,
                la[fake],
                ge[fake]
            )

            nonadd = _interaction_test(
                sc_fake,
                la[fake],
                ge[fake]
            )

            cw = {
                "eta2_real": np.nan,
                "eta2_fake": np.nan,
                "ratio_fr": np.nan,
            }

        else:

            var_fake = np.nan

            sr = {
                "eta2_lang": np.nan,
                "eta2_system": np.nan,
                "eta2_cell": np.nan,
                "eta2_system_within_lang": np.nan,
                "n_obs": int(fake.sum()),
                "n_languages": len(np.unique(la[fake])),
                "n_systems": len(systems),
                "n_cells": np.nan,
            }

            nonadd = {
                "eta2_nonadd": np.nan,
                "p_nonadd": np.nan,
                "n_obs": 0,
                "n_languages": 0,
                "n_systems": 0,
                "n_cells": 0,
                "df_nonadd": 0,
            }

            cw = _srh_classwise(sc, la, lb)

        row = {
            "family": fam,
            "n_features": len(cols),
            "generator_factor": generator_col,
            "preprocessing": "median+conditional_log1p+zscore",
            "projection_H_d": "PC1_global",
            "projection_eta2": (
                "PC1_fake" if multi else "PC1_global"
            ),
            "pc1_var_global": var_global,
            "pc1_var_fake": var_fake,
            "H_mean": hm,
            "H_cv": hc,
            "cohens_d": d_global,
            "n_languages_H": len(hv),
            "n_languages_d": int(valid_d.sum()),
            "n_direction_reversals": (
                int(np.sum(dv[valid_d] < 0))
                if np.isfinite(d_global) and d_global > 0
                else np.nan
            ),
            **sr,
            **cw,
            "eta2_nonadd": nonadd["eta2_nonadd"],
            "p_nonadd_raw": nonadd["p_nonadd"],
            "nonadd_n_obs": nonadd["n_obs"],
            "nonadd_n_languages": nonadd["n_languages"],
            "nonadd_n_systems": nonadd["n_systems"],
            "nonadd_n_cells": nonadd["n_cells"],
            "nonadd_df": nonadd["df_nonadd"],
        }

        row.update({
            f"H_{lang}": value
            for lang, value in hbl.items()
        })

        row.update({
            f"d_{lang}": value
            for lang, value in dbl.items()
        })

        records.append(row)

        cprint(
            f"SQ1 {fam}: H={hm:.4f}, "
            f"d={d_global:.4f}"
        )

    result = pd.DataFrame(records)

    result["p_nonadd_bh"] = bh_correct_interactions(
        result["p_nonadd_raw"]
    )

    result = result.sort_values(
        "H_mean", ascending=False
    )

    _write_csv(result, path)

    return result


def _kw_by_class(
    scores,
    labels,
    languages,
    selected_languages,
    cv
):
    groups = []

    for lang in selected_languages:

        g = scores[
            (labels == cv) & (languages == lang)
        ]

        g = g[np.isfinite(g)]

        if len(g) >= MIN_SAMPLES_KW:
            groups.append(g)

    n_groups = len(groups)
    n = sum(map(len, groups))

    if n_groups < 2:
        return np.nan, np.nan, n_groups, n

    try:
        h, p = kruskal(*groups)

    except ValueError:
        return np.nan, np.nan, n_groups, n

    return (
        float(p),
        float(h / (n - 1)),
        n_groups,
        n
    )


def sq2(
    df,
    families,
    tables_dir,
    languages,
    out_name="SQ2_invariance.csv"
):
    path = _table_path(tables_dir, out_name)

    lb = df["label"].values
    la = df["language"].values

    records = []

    for fam, cols in families.items():

        sc, variance, _ = _global_projection(
            df, cols
        )

        a = sc[(lb == 1) & np.isfinite(sc)]
        b = sc[(lb == 0) & np.isfinite(sc)]

        if min(len(a), len(b)) >= 2:

            u, pmw = mannwhitneyu(
                a,
                b,
                alternative="two-sided"
            )

            rb = abs(
                1 - 2 * u / (len(a) * len(b))
            )

        else:
            pmw = rb = np.nan

        pkf, ef, nkf, nf = _kw_by_class(
            sc, lb, la, languages, 1
        )

        pkr, er, nkr, nr = _kw_by_class(
            sc, lb, la, languages, 0
        )

        records.append({
            "family": fam,
            "projection": "PC1_global",
            "preprocessing": "median+conditional_log1p+zscore",
            "pc1_variance_ratio": variance,
            "rb": rb,
            "p_mw_raw": pmw,
            "p_kwf_raw": pkf,
            "p_kwr_raw": pkr,
            "eta2_kw_fake": ef,
            "eta2_kw_real": er,
            "n_groups_kwf": nkf,
            "n_groups_kwr": nkr,
            "n_obs_kwf": nf,
            "n_obs_kwr": nr,
        })

    result = pd.DataFrame(records)

    for raw, corrected in [
        ("p_mw_raw", "p_mw_corrected"),
        ("p_kwf_raw", "p_kwf_corrected"),
        ("p_kwr_raw", "p_kwr_corrected"),
    ]:

        result[corrected] = bh_correct_interactions(
            result[raw]
        )

    result["discriminative"] = (
        result["p_mw_corrected"] < ALPHA
    )

    result["stable_fake"] = (
        (result["p_kwf_corrected"] >= ALPHA)
        & (result["n_groups_kwf"] >= 2)
    )

    result["stable_real"] = (
        (result["p_kwr_corrected"] >= ALPHA)
        & (result["n_groups_kwr"] >= 2)
    )

    result["language_independent"] = (
        result["discriminative"]
        & result["stable_fake"]
        & result["stable_real"]
    )

    _write_csv(result, path)

    return result


def _analysis_key(
    df,
    families,
    protocol,
    held_values,
    extra=None
):
    cols = list(dict.fromkeys(
        ["label", "language"]
        + [
            c for c in (
                "filepath",
                "generator",
                "model_name"
            )
            if c in df
        ]
        + [
            c for cs in families.values()
            for c in cs
        ]
    ))

    metadata = {
        "version": CACHE_VERSION,
        "protocol": protocol,
        "held_values": [
            str(h) for h in held_values
        ],
        "families": [
            (f, list(cs))
            for f, cs in families.items()
        ],
        "seeds": SEEDS,
        "extra": extra,
        "columns": cols,
    }

    digest = hashlib.sha256(
        json.dumps(
            metadata, sort_keys=True
        ).encode()
    )

    digest.update(
        pd.util.hash_pandas_object(
            df[cols],
            index=False
        ).to_numpy(
            dtype=np.uint64
        ).tobytes()
    )

    return digest.hexdigest()


def _load_checkpoint(path, key):

    if not path.exists():
        return []

    saved = pd.read_pickle(path)

    if (
        not isinstance(saved, dict)
        or saved.get("key") != key
    ):

        logger.warning(
            f"Checkpoint not compatible: {path.name}"
        )

        return []

    return saved["records"]


def _save_checkpoint(path, key, records):

    tmp = path.with_name(path.name + ".tmp")

    pd.to_pickle({
        "key": key,
        "records": records
    }, tmp)

    tmp.replace(path)


def _models(df, model_name_col="model_name"):

    if model_name_col not in df:
        raise ValueError(
            "LOGO requires the synthesis-system identifier."
        )

    values = df.loc[
        df["label"] == 1,
        model_name_col
    ]

    if (
        values.isna().any()
        or values.astype(str).isin(
            ["", "real", "unknown"]
        ).any()
    ):

        raise ValueError(
            "Invalid synthetic system identifier."
        )

    return sorted(values.unique().tolist())


def _split_fold(
    df,
    held,
    protocol,
    model_name_col="model_name"
):
    seed = _stable_seed(held)

    if protocol == "LOLO":

        mask = df["language"] == held

        dtr = df.loc[~mask].copy()
        dte = df.loc[mask].copy()

    elif protocol == "LOGO":

        real = df.loc[df["label"] == 0].copy()
        fake = df.loc[df["label"] == 1].copy()

        dtef = fake.loc[
            fake[model_name_col] == held
        ]

        dtrf = fake.loc[
            fake[model_name_col] != held
        ]

        n = min(len(dtef), len(real))

        rte = (
            real.sample(
                n=n,
                random_state=seed
            )
            if len(real) >= len(dtef)
            else real
        )

        rtr = real.drop(rte.index)

        dtr = pd.concat(
            [dtrf, rtr],
            ignore_index=True
        )

        dte = pd.concat(
            [dtef, rte],
            ignore_index=True
        )

    else:

        raise ValueError(
            f"Unsupported protocol: {protocol}"
        )

    if (
        set(dtr["label"].unique()) != {0, 1}
        or set(dte["label"].unique()) != {0, 1}
    ):

        raise ValueError(
            f"Invalid binary partition for {protocol}: {held}"
        )

    return dtr, dte, seed


def _add_seed_columns(
    row,
    result,
    prefix="rf"
):
    for metric in result["seed_metrics"]:

        seed = int(metric["seed"])

        row[f"auc_{prefix}_seed_{seed}"] = metric["auc"]
        row[f"eer_{prefix}_seed_{seed}"] = metric["eer"]

    return row


def _write_protocol_summary(
    dout,
    tables_dir,
    out_name
):
    records = []

    for fam, sub in dout.groupby(
        "family", sort=False
    ):

        if sub["held_out"].duplicated().any():
            raise ValueError(
                f"Duplicate held-out units: {fam}"
            )

        auc_cols = [
            f"auc_rf_seed_{s}" for s in SEEDS
        ]

        eer_cols = [
            f"eer_rf_seed_{s}" for s in SEEDS
        ]

        summary = _summarize_protocol_auc(
            sub[auc_cols].to_numpy(dtype=float)
        )

        row = {
            "protocol": sub["protocol"].iloc[0],
            "family": fam,
            "n_held_out": summary["n_held_out"],
            "auc_rf": summary["auc"],
            "ci_lo_rf": summary["ci_lo"],
            "ci_hi_rf": summary["ci_hi"],
            "auc_seed_sd_rf": summary["auc_seed_sd"],
            "eer_rf": float(
                sub[eer_cols].to_numpy(
                    dtype=float
                ).mean()
            ),
        }

        for seed in SEEDS:

            name = f"macro_auc_seed_{seed}"
            row[name] = summary[name]

        records.append(row)

    result = pd.DataFrame(records).sort_values(
        "auc_rf", ascending=False
    )

    path = _table_path(
        tables_dir,
        f"{Path(out_name).stem}_summary.csv"
    )

    _write_csv(result, path)

    return result


def _sq3(
    df,
    families,
    tables_dir,
    ckpt_dir,
    held_values,
    protocol,
    out_name,
    ckpt_name,
    run_lr=False
):
    df = df.reset_index(drop=True)

    held_values = list(held_values)

    path = _table_path(tables_dir, out_name)
    cp = _table_path(ckpt_dir, ckpt_name)

    key = _analysis_key(
        df,
        families,
        protocol,
        held_values,
        run_lr
    )

    records = _load_checkpoint(cp, key)

    done = {
        (r["held_out"], r["family"])
        for r in records
    }

    for held in held_values:

        if all(
            (held, fam) in done
            for fam in families
        ):

            continue

        dtr, dte, seed = _split_fold(
            df, held, protocol
        )

        for fam, cols in families.items():

            if (held, fam) in done:
                continue

            Xtr, ytr, Xte, yte = _fold(
                dtr, dte, cols, seed
            )

            rf = _multiseed(
                Xtr, ytr, Xte, yte
            )

            params = rf["best_params"]

            row = {
                "protocol": protocol,
                "held_out": held,
                "family": fam,
                "auc_rf": rf["auc"],
                "eer_rf": rf["eer"],
                "auc_seed_sd_rf": rf["auc_seed_sd"],
                "balanced_acc_rf": rf["balanced_acc"],
                "f1_rf": rf["f1"],
                "n_train": len(ytr),
                "n_test": len(yte),
                "n_test_real": int(np.sum(yte == 0)),
                "n_test_fake": int(np.sum(yte == 1)),
                "rf_n_estimators": params["n_estimators"],
                "rf_max_depth": params["max_depth"],
            }

            _add_seed_columns(row, rf)

            if run_lr:

                lr = _multiseed(
                    Xtr,
                    ytr,
                    Xte,
                    yte,
                    lr_only=True
                )

                row.update({
                    "auc_lr": lr["auc"],
                    "eer_lr": lr["eer"],
                    "balanced_acc_lr": lr["balanced_acc"],
                    "f1_lr": lr["f1"],
                    "lr_C": lr["best_params"]["C"],
                })

                _add_seed_columns(
                    row, lr, prefix="lr"
                )

            records.append(row)

            done.add((held, fam))

            cprint(
                f"{protocol} {held} {fam}: "
                f"AUC={rf['auc']:.4f}, "
                f"EER={rf['eer']:.4f}"
            )

            _save_checkpoint(
                cp, key, records
            )

            _write_csv(
                pd.DataFrame(records),
                path
            )

    expected = {
        (h, f)
        for h in held_values
        for f in families
    }

    if (
        done != expected
        or len(records) != len(expected)
    ):

        raise ValueError(
            "Incomplete or duplicated protocol results."
        )

    result = pd.DataFrame(records)

    _write_csv(result, path)

    _write_protocol_summary(
        result,
        tables_dir,
        out_name
    )

    return result


def sq3_lolo(
    df,
    families,
    tables_dir,
    ckpt_dir,
    languages,
    out_name="SQ3_lolo.csv",
    ckpt_name="lolo.pkl",
    run_lr=False
):
    return _sq3(
        df,
        families,
        tables_dir,
        ckpt_dir,
        languages,
        "LOLO",
        out_name,
        ckpt_name,
        run_lr
    )


def sq3_logo(
    df,
    families,
    tables_dir,
    ckpt_dir,
    out_name="SQ3_logo.csv",
    ckpt_name="logo.pkl"
):
    models = _models(df)

    if len(models) < 2:
        return None

    return _sq3(
        df,
        families,
        tables_dir,
        ckpt_dir,
        models,
        "LOGO",
        out_name,
        ckpt_name
    )


def exact_spearman(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != (9,) or y.shape != (9,):

        raise ValueError(
            "Exact family-level test requires nine paired values."
        )

    if (
        not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
    ):

        raise ValueError(
            "Missing values in family-level correlation."
        )

    a = rankdata(x)
    b = rankdata(y)

    a = a - a.mean()
    b = b - b.mean()

    denom = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denom == 0:
        return np.nan, np.nan

    obs = float(
        np.sum(a * b) / denom
    )

    count = 0
    total = 0

    it = permutations(b.tolist())

    while True:

        batch = list(islice(it, 8192))

        if not batch:
            break

        stats = (
            np.sum(
                np.asarray(batch) * a,
                axis=1
            ) / denom
        )

        count += int(np.sum(
            np.abs(stats) >= abs(obs) - 1e-12
        ))

        total += len(batch)

    return obs, float(count / total)


def _protocol_macro(data, name):

    rows = []

    for fam, sub in data.groupby(
        "family", sort=False
    ):

        cols = [
            f"auc_rf_seed_{s}" for s in SEEDS
        ]

        summary = _summarize_protocol_auc(
            sub[cols].to_numpy(dtype=float)
        )

        rows.append({
            "family": fam,
            f"auc_{name}": summary["auc"]
        })

    return pd.DataFrame(rows)


def write_geometry_lolo_correlation(
    geometry,
    dlolo,
    tables_dir,
    out_name="SQ3_geometry_lolo_correlation.csv"
):
    lolo = _protocol_macro(
        dlolo, "lolo"
    )

    paired = geometry[
        ["family", "H_mean"]
    ].merge(
        lolo,
        on="family",
        validate="one_to_one"
    ).sort_values("family")

    rho, p = exact_spearman(
        paired["H_mean"],
        paired["auc_lolo"]
    )

    result = pd.DataFrame([{
        "n_families": len(paired),
        "spearman_rho": rho,
        "p_exact_two_sided": p,
        "n_permutations": 362880,
    }])

    _write_csv(
        result,
        _table_path(tables_dir, out_name)
    )

    return result


def compute_delta(
    dlolo,
    dlogo,
    tables_dir,
    out_name="SQ3_delta.csv"
):
    lolo = _protocol_macro(
        dlolo, "lolo"
    )

    if dlogo is None or dlogo.empty:

        result = lolo.assign(
            auc_logo=np.nan,
            delta=np.nan
        )

    else:

        logo = _protocol_macro(
            dlogo, "logo"
        )

        result = lolo.merge(
            logo,
            on="family",
            validate="one_to_one"
        )

        if (
            len(result) != len(lolo)
            or len(result) != len(logo)
        ):

            raise ValueError(
                "Descriptor families differ between protocols."
            )

        result["delta"] = (
            result["auc_logo"]
            - result["auc_lolo"]
        )

        result = result.sort_values("delta")

    _write_csv(
        result,
        _table_path(tables_dir, out_name)
    )

    return result


def _positive_class_shap(explainer, X):

    sv = explainer.shap_values(X)

    if isinstance(sv, list):

        sv = sv[1]

    else:

        sv = np.asarray(sv)

        if sv.ndim == 3:
            sv = sv[:, :, 1]

    sv = np.asarray(sv, dtype=float)

    if (
        sv.shape != X.shape
        or not np.all(np.isfinite(sv))
    ):

        raise ValueError(
            "Unexpected SHAP output shape or non-finite values."
        )

    return np.abs(sv)


def _write_shap_derived_outputs(
    dout,
    families,
    tables_dir,
    protocol,
    out_name
):
    result = dout.copy()

    phi_cols = [
        f"phi_{f}" for f in families
    ]

    total_cols = [
        f"total_{f}" for f in families
    ]

    phi_denom = result[
        phi_cols
    ].sum(axis=1).replace(0, np.nan)

    total_denom = result[
        total_cols
    ].sum(axis=1).replace(0, np.nan)

    for fam in families:

        result[f"share_{fam}"] = (
            100.0
            * result[f"phi_{fam}"]
            / phi_denom
        )

        result[f"total_share_{fam}"] = (
            100.0
            * result[f"total_{fam}"]
            / total_denom
        )

    measure_cols = (
        phi_cols
        + total_cols
        + [
            f"{prefix}_{fam}"
            for prefix in ("share", "total_share")
            for fam in families
        ]
    )

    grouped = result.groupby(
        ["protocol", "strata"],
        sort=False
    )

    macro = grouped[
        measure_cols
    ].mean().reset_index()

    counts = grouped.agg(
        n_folds=("held_out", "nunique"),
        n_sampled=("n", "sum")
    ).reset_index()

    macro = counts.merge(
        macro,
        on=["protocol", "strata"]
    )

    stem = Path(out_name).stem

    _write_csv(
        macro,
        _table_path(
            tables_dir,
            f"{stem}_summary.csv"
        )
    )

    records = []

    for held, sub in result.groupby(
        "held_out", sort=False
    ):

        strata = sub.set_index("strata")

        for err, ctrl in [
            ("FP", "TN"),
            ("FN", "TP")
        ]:

            if (
                err not in strata.index
                or ctrl not in strata.index
            ):

                continue

            e = strata.loc[err]
            c = strata.loc[ctrl]

            if min(e["n"], c["n"]) < SHAP_MIN_STRATUM:
                continue

            row = {
                "held_out": held,
                "protocol": protocol,
                "error_type": err,
                "n_error": int(e["n"]),
                "n_correct": int(c["n"]),
            }

            for fam in families:

                row[f"delta_share_{fam}"] = (
                    e[f"share_{fam}"]
                    - c[f"share_{fam}"]
                )

                row[f"delta_total_share_{fam}"] = (
                    e[f"total_share_{fam}"]
                    - c[f"total_share_{fam}"]
                )

            records.append(row)

    contrast_cols = [
        "held_out",
        "protocol",
        "error_type",
        "n_error",
        "n_correct"
    ] + [
        f"{prefix}_{fam}"
        for fam in families
        for prefix in (
            "delta_share",
            "delta_total_share"
        )
    ]

    delta = pd.DataFrame(
        records,
        columns=contrast_cols
    )

    delta_stem = stem.replace(
        "SQ4_shap_",
        "SQ4_delta_shap_",
        1
    )

    if delta_stem == stem:
        delta_stem = stem + "_delta"

    _write_csv(
        delta,
        _table_path(
            tables_dir,
            f"{delta_stem}.csv"
        )
    )

    performance = result[[
        "protocol",
        "held_out",
        "auc",
        "eer",
        "n_test"
    ]].drop_duplicates()

    _write_csv(
        performance,
        _table_path(
            tables_dir,
            f"{stem}_performance.csv"
        )
    )

    perf_macro = pd.DataFrame([{
        "protocol": protocol,
        "n_held_out": performance["held_out"].nunique(),
        "auc": performance["auc"].mean(),
        "eer": performance["eer"].mean(),
    }])

    _write_csv(
        perf_macro,
        _table_path(
            tables_dir,
            f"{stem}_performance_summary.csv"
        )
    )

    return result


def sq4(
    df,
    families,
    tables_dir,
    ckpt_dir,
    held_out_values,
    protocol="lolo",
    out_name=None,
    ckpt_name=None,
    model_name_col="model_name"
):
    if shap_lib is None:

        logger.warning(
            "SHAP is not installed; SQ4 was not executed."
        )

        return None

    protocol = protocol.lower()

    if protocol not in ("lolo", "logo"):

        raise ValueError(
            "Unsupported SHAP protocol."
        )

    df = df.reset_index(drop=True)

    held_values = sorted(held_out_values)

    out_name = (
        out_name
        or f"SQ4_shap_{protocol}.csv"
    )

    ckpt_name = (
        ckpt_name
        or f"shap_{protocol}_ckpt.pkl"
    )

    path = _table_path(
        tables_dir, out_name
    )

    cp = _table_path(
        ckpt_dir, ckpt_name
    )

    key = _analysis_key(
        df,
        families,
        f"SHAP_{protocol}",
        held_values,
        model_name_col
    )

    records = _load_checkpoint(cp, key)

    done = {
        r["held_out"] for r in records
    }

    all_cols = [
        c for cs in families.values()
        for c in cs
    ]

    if (
        len(all_cols) != 155
        or len(families) != 9
        or len(set(all_cols)) != 155
    ):

        raise ValueError(
            "SQ4 requires all nine families and 155 distinct dimensions."
        )

    for held in held_values:

        if held in done:
            continue

        dtr, dte, seed = _split_fold(
            df,
            held,
            protocol.upper(),
            model_name_col
        )

        Xtr, ytr, Xte, yte = _fold(
            dtr,
            dte,
            all_cols,
            seed
        )

        clf = _rf(
            SEEDS[0],
            n_estimators=150,
            max_depth=12
        )

        clf.fit(Xtr, ytr)

        yp = clf.predict_proba(Xte)[:, 1]

        auc = float(
            roc_auc_score(yte, yp)
        )

        eer, threshold = _eer(yte, yp)

        if not np.isfinite(threshold):

            raise ValueError(
                f"Invalid EER threshold: {held}"
            )

        yb = (yp >= threshold).astype(int)

        outcomes = np.where(
            (yte == 1) & (yb == 1),
            "TP",
            np.where(
                (yte == 0) & (yb == 0),
                "TN",
                np.where(
                    yte == 1,
                    "FN",
                    "FP"
                )
            )
        )

        rng = np.random.default_rng(SEEDS[0])

        ns = min(
            SHAP_MAX_SAMPLES,
            len(Xte)
        )

        ids = rng.choice(
            len(Xte),
            ns,
            replace=False
        )

        explainer = shap_lib.TreeExplainer(
            clf,
            feature_perturbation="tree_path_dependent",
            model_output="raw"
        )

        sv = _positive_class_shap(
            explainer, Xte[ids]
        )

        sampled_outcomes = outcomes[ids]

        fold_records = []

        for stratum in (
            "TP", "TN", "FP", "FN"
        ):

            mask = sampled_outcomes == stratum

            if not np.any(mask):
                continue

            mean_shap = sv[mask].mean(axis=0)

            row = {
                "held_out": held,
                "protocol": protocol,
                "strata": stratum,
                "n": int(mask.sum()),
                "n_test": len(yte),
                "n_sampled_fold": ns,
                "auc": auc,
                "eer": eer,
                "eer_threshold": threshold,
            }

            offset = 0

            for fam, cols in families.items():

                part = mean_shap[
                    offset:offset + len(cols)
                ]

                row[f"phi_{fam}"] = float(
                    part.mean()
                )

                row[f"total_{fam}"] = float(
                    part.sum()
                )

                offset += len(cols)

            fold_records.append(row)

        records.extend(fold_records)

        done.add(held)

        _save_checkpoint(
            cp, key, records
        )

        _write_csv(
            pd.DataFrame(records),
            path
        )

        cprint(
            f"SQ4 {protocol} {held}: "
            f"AUC={auc:.4f}, EER={eer:.4f}"
        )

    if done != set(held_values):

        raise ValueError(
            "Incomplete SHAP protocol."
        )

    if not records:
        return None

    result = _write_shap_derived_outputs(
        pd.DataFrame(records),
        families,
        tables_dir,
        protocol,
        out_name
    )

    _write_csv(result, path)

    return result
