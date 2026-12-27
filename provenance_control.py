
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.classifiers import SEEDS, _fold, _multiseed
from src.common import _seed
from src.features import FAMILY_DIMS, families_from_columns
from src.sq_pipeline import exact_spearman

SHARED_LANGUAGES = ("en", "es", "fr", "ru")

GGMDDC_TO_ISO = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "russian": "ru",
}

N_FOLDS = 5
N_LOGO_FOLDS = 55
SEED = 42


def existing_file(value):

    path = Path(value).expanduser()

    if not path.is_file():
        raise argparse.ArgumentTypeError(
            f"File not found: {path}"
        )

    return path


def parse_args():

    parser = argparse.ArgumentParser(
        description="Genuine-speech corpus provenance control."
    )

    parser.add_argument(
        "--mailabs-features",
        required=True,
        type=existing_file
    )

    parser.add_argument(
        "--ggmddc-features",
        required=True,
        type=existing_file
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--logo-results",
        type=existing_file,
        default=None
    )

    return parser.parse_args()


def _feature_families(df):

    families = families_from_columns(df.columns)

    dimensions = {
        family: len(cols)
        for family, cols in families.items()
    }

    if dimensions != FAMILY_DIMS:

        raise ValueError(
            f"Invalid acoustic descriptor dimensions: {dimensions}"
        )

    all_cols = [
        col for cols in families.values()
        for col in cols
    ]

    if len(set(all_cols)) != 155:

        raise ValueError(
            "Expected 155 distinct acoustic descriptors."
        )

    if not all(
        pd.api.types.is_numeric_dtype(df[c])
        for c in all_cols
    ):

        raise ValueError(
            "Acoustic descriptors must be numeric."
        )

    return families


def load_genuine_features(
    mailabs_path,
    ggmddc_path
):
    dm = pd.read_pickle(mailabs_path)
    dg = pd.read_pickle(ggmddc_path)

    dm = dm.loc[dm["label"] == 0].copy()
    dg = dg.loc[dg["label"] == 0].copy()

    dm["language"] = (
        dm["language"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    dg["language"] = (
        dg["language"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    dg["language"] = dg["language"].replace(
        GGMDDC_TO_ISO
    )

    dm = dm.loc[
        dm["language"].isin(SHARED_LANGUAGES)
    ].reset_index(drop=True)

    dg = dg.loc[
        dg["language"].isin(SHARED_LANGUAGES)
    ].reset_index(drop=True)

    fm = _feature_families(dm)
    fg = _feature_families(dg)

    for family in FAMILY_DIMS:

        if set(fm[family]) != set(fg[family]):

            raise ValueError(
                f"Feature columns differ between corpora: {family}"
            )

    dm["corpus"] = 0
    dm["label"] = 0

    dg["corpus"] = 1
    dg["label"] = 1

    rng = np.random.default_rng(SEED)

    balanced_m = []
    balanced_g = []

    counts = {}

    for language in SHARED_LANGUAGES:

        ml = dm.loc[
            dm["language"] == language
        ]

        gg = dg.loc[
            dg["language"] == language
        ]

        n = min(len(ml), len(gg))

        if n < N_FOLDS:

            raise ValueError(
                f"Insufficient genuine recordings: {language}"
            )

        ml_idx = rng.choice(
            ml.index.to_numpy(),
            n,
            replace=False
        )

        gg_idx = rng.choice(
            gg.index.to_numpy(),
            n,
            replace=False
        )

        balanced_m.append(ml.loc[ml_idx])
        balanced_g.append(gg.loc[gg_idx])

        counts[language] = n

    dm = pd.concat(
        balanced_m,
        ignore_index=True
    )

    dg = pd.concat(
        balanced_g,
        ignore_index=True
    )

    df = pd.concat(
        [dm, dg],
        ignore_index=True
    )

    print(
        f"Matched recordings per corpus and language: {counts}"
    )

    print(
        f"Balanced control set: {len(df):,} genuine recordings"
    )

    return df, len(dm)


def _validate_control(df):

    if (
        set(df["language"].unique())
        != set(SHARED_LANGUAGES)
    ):

        raise ValueError(
            "The four shared languages must be represented."
        )

    if not np.array_equal(
        df["label"].values,
        df["corpus"].values
    ):

        raise ValueError(
            "Labels must correspond to genuine corpus identity."
        )

    counts = (
        df.groupby(["language", "corpus"])
        .size()
        .unstack(fill_value=0)
    )

    if set(counts.columns) != {0, 1}:

        raise ValueError(
            "Both genuine corpora must be represented."
        )

    if (counts[0] != counts[1]).any():

        raise ValueError(
            "Corpus counts must be equal within every language."
        )

    if (counts[0] < N_FOLDS).any():

        raise ValueError(
            "Insufficient recordings for stratified validation."
        )

    return counts


def read_logo_auc(path):

    data = pd.read_csv(path)

    if "family" not in data:

        raise ValueError(
            "Missing descriptor-family column in LOGO results."
        )

    if "protocol" in data:

        data = data.loc[
            data["protocol"]
            .astype(str)
            .str.upper() == "LOGO"
        ].copy()

    if set(data["family"].unique()) != set(FAMILY_DIMS):

        raise ValueError(
            "LOGO results must contain the nine descriptor families."
        )

    seed_cols = [
        f"auc_rf_seed_{seed}"
        for seed in SEEDS
    ]

    present = [
        col for col in seed_cols
        if col in data
    ]

    if present and len(present) != len(SEEDS):

        raise ValueError(
            "Incomplete classifier-seed columns in LOGO results."
        )

    if len(present) == len(SEEDS):

        matrix = data[seed_cols].to_numpy(
            dtype=float
        )

        if not np.all(np.isfinite(matrix)):

            raise ValueError(
                "Missing seed-level LOGO AUC values."
            )

        data["logo_auc"] = matrix.mean(axis=1)

    else:

        for col in (
            "auc_rf",
            "logo_auc",
            "auc_logo",
            "auc"
        ):

            if col in data:

                data["logo_auc"] = pd.to_numeric(
                    data[col],
                    errors="raise"
                )

                break

        else:

            raise ValueError(
                "Missing LOGO AUC column."
            )

    values = data["logo_auc"].to_numpy(
        dtype=float
    )

    if (
        not np.all(np.isfinite(values))
        or np.any((values < 0) | (values > 1))
    ):

        raise ValueError(
            "Invalid LOGO AUC values."
        )

    if "held_out" in data:

        if data[
            ["family", "held_out"]
        ].duplicated().any():

            raise ValueError(
                "Duplicated family-system LOGO results."
            )

        systems = [
            set(group["held_out"])
            for _, group in data.groupby("family")
        ]

        if any(
            len(s) != N_LOGO_FOLDS
            for s in systems
        ):

            raise ValueError(
                "Expected 55 held-out synthesis systems per family."
            )

        if any(
            s != systems[0]
            for s in systems[1:]
        ):

            raise ValueError(
                "LOGO systems differ across descriptor families."
            )

    else:

        if data["family"].duplicated().any():

            raise ValueError(
                "Missing held-out system identifiers in LOGO results."
            )

        if (
            "n_held_out" in data
            and not (
                data["n_held_out"] == N_LOGO_FOLDS
            ).all()
        ):

            raise ValueError(
                "LOGO summary must cover 55 synthesis systems."
            )

    return data.groupby(
        "family",
        as_index=False
    )["logo_auc"].mean()


def _cell_audit(df):

    counts = df.groupby(
        ["corpus", "language"]
    ).size()

    return ";".join(
        f"{corpus}_{language}:{n}"
        for (corpus, language), n in counts.items()
    )


def _evaluate_fold(
    train_df,
    test_df,
    columns,
    family,
    protocol,
    held_out,
    seed,
    median_only,
    grid_search
):
    Xtr, ytr, Xte, yte = _fold(
        train_df,
        test_df,
        columns,
        fold_seed=seed,
        median_only=median_only
    )

    result = _multiseed(
        Xtr,
        ytr,
        Xte,
        yte,
        grid_search=grid_search
    )

    params = result["best_params"]

    row = {
        "family": family,
        "protocol": protocol,
        "held_out": held_out,
        "auc": result["auc"],
        "eer": result["eer"],
        "auc_seed_sd": result["auc_seed_sd"],
        "n_train": len(ytr),
        "n_test": len(yte),
        "rf_n_estimators": params["n_estimators"],
        "rf_max_depth": params["max_depth"],
        "test_cell_counts": _cell_audit(test_df),
    }

    for metric in result["seed_metrics"]:

        s = int(metric["seed"])

        row[f"auc_seed_{s}"] = metric["auc"]
        row[f"eer_seed_{s}"] = metric["eer"]

    print(
        f"{family} {protocol} {held_out}: "
        f"AUC={result['auc']:.4f}"
    )

    return row


def run_provenance_control(
    df,
    families,
    output_dir,
    logo_results_path=None
):
    _seed(SEED)

    df = df.reset_index(drop=True)

    counts = _validate_control(df)

    tables_dir = (
        Path(output_dir).expanduser()
        / "tables"
    )

    tables_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    counts.rename(columns={
        0: "M-AILABS",
        1: "GGMDDC"
    }).reset_index().to_csv(
        tables_dir / "provenance_balanced_counts.csv",
        index=False
    )

    strata = (
        df["corpus"].astype(str)
        + "_"
        + df["language"].astype(str)
    )

    splitter = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    cv_splits = list(
        splitter.split(df, strata)
    )

    cv_records = []
    lolo_records = []
    summaries = []

    for family, columns in families.items():

        cv_rows = []
        lolo_rows = []

        for fold_index, (
            train_index,
            test_index
        ) in enumerate(cv_splits):

            row = _evaluate_fold(
                df.iloc[train_index],
                df.iloc[test_index],
                columns,
                family,
                "CV5",
                fold_index,
                fold_index,
                median_only=False,
                grid_search=True
            )

            row["fold"] = fold_index

            cv_rows.append(row)

        for fold_index, language in enumerate(
            SHARED_LANGUAGES
        ):

            mask = df["language"] == language

            row = _evaluate_fold(
                df.loc[~mask],
                df.loc[mask],
                columns,
                family,
                "LOLO",
                language,
                fold_index,
                median_only=True,
                grid_search=False
            )

            lolo_rows.append(row)

        cv_aucs = np.array(
            [r["auc"] for r in cv_rows],
            dtype=float
        )

        lolo_aucs = np.array(
            [r["auc"] for r in lolo_rows],
            dtype=float
        )

        if (
            not np.all(np.isfinite(cv_aucs))
            or not np.all(np.isfinite(lolo_aucs))
        ):

            raise ValueError(
                f"Incomplete provenance results: {family}"
            )

        summaries.append({
            "family": family,
            "n_features": len(columns),
            "n_cv_folds": len(cv_rows),
            "provenance_auc": float(
                cv_aucs.mean()
            ),
            "provenance_auc_sd": float(
                cv_aucs.std(ddof=0)
            ),
            "provenance_eer": float(
                np.mean([r["eer"] for r in cv_rows])
            ),
            "n_lolo_folds": len(lolo_rows),
            "provenance_lolo_auc": float(
                lolo_aucs.mean()
            ),
            "provenance_lolo_auc_sd": float(
                lolo_aucs.std(ddof=0)
            ),
            "provenance_lolo_eer": float(
                np.mean([r["eer"] for r in lolo_rows])
            ),
        })

        cv_records.extend(cv_rows)
        lolo_records.extend(lolo_rows)

    result = pd.DataFrame(
        summaries
    ).sort_values(
        "provenance_auc",
        ascending=False
    )

    if logo_results_path is not None:

        logo = read_logo_auc(
            logo_results_path
        )

        result = result.merge(
            logo,
            on="family",
            how="left",
            validate="one_to_one"
        )

        rho, p = exact_spearman(
            result["provenance_auc"].to_numpy(),
            result["logo_auc"].to_numpy()
        )

        result["spearman_rho_vs_logo"] = rho
        result["spearman_p_vs_logo"] = p

        pd.DataFrame([{
            "n_families": 9,
            "spearman_rho": rho,
            "p_exact_two_sided": p,
            "n_permutations": 362880,
        }]).to_csv(
            tables_dir / "provenance_correlation.csv",
            index=False
        )

    result.to_csv(
        tables_dir / "provenance_control.csv",
        index=False
    )

    pd.DataFrame(cv_records).to_csv(
        tables_dir / "provenance_control_per_fold.csv",
        index=False
    )

    pd.DataFrame(lolo_records).to_csv(
        tables_dir / "provenance_control_lolo_per_fold.csv",
        index=False
    )

    print(
        result[[
            "family",
            "provenance_auc",
            "provenance_auc_sd",
            "provenance_lolo_auc"
        ]].to_string(index=False)
    )

    return result


def main():

    args = parse_args()

    data, n_per_corpus = load_genuine_features(
        args.mailabs_features,
        args.ggmddc_features
    )

    families = _feature_families(data)

    print(
        f"Recordings per genuine corpus: {n_per_corpus:,}"
    )

    run_provenance_control(
        data,
        families,
        args.output_dir,
        logo_results_path=args.logo_results
    )


if __name__ == "__main__":
    main()
