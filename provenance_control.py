import argparse
import hashlib
import json
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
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

MLAAD_REFERENCE_SHA256 = (
    "18050ae10dfe0aef7df56c417e8ea581"
    "b6709aa92d1b8b21a1c8709f5b2f6caf"
)

GGMDDC_REFERENCE_SHA256 = (
    "0a4ac5a3837d3fb804d9eed6feff6615"
    "f0e39aaf1d117833fd03066b63cdf6db"
)

MLAAD_REFERENCE_SHAPE = (98792, 163)
GGMDDC_REFERENCE_SHAPE = (62097, 163)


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

    parser.add_argument(
        "--allow-unverified-inputs",
        action="store_true",
        help="Permit exploratory analyses with unverified feature tables or LOGO results."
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


def _sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _load_reference(path, expected_sha256, expected_shape, allow_unverified):
    actual = _sha256_file(path)
    matches = actual == expected_sha256

    if not matches:
        message = (
            f"Feature table SHA-256 mismatch: {path}. "
            f"Expected {expected_sha256}; observed {actual}."
        )

        if not allow_unverified:
            raise ValueError(message)

        warnings.warn(message)

    df = pd.read_pickle(path)

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if matches and tuple(df.shape) != expected_shape:
        raise ValueError(f"Unexpected reference table shape: {df.shape}")

    if not df.columns.is_unique:
        raise ValueError("Duplicate feature column names.")

    required = ["filepath", "language", "label"]

    if not set(required).issubset(df.columns):
        raise ValueError("Missing recording metadata.")

    if df[required].isna().any().any():
        raise ValueError("Missing recording metadata.")

    if (
        df["filepath"].astype(str).str.strip().eq("").any()
        or df["filepath"].duplicated().any()
    ):
        raise ValueError("Empty or duplicate recording paths.")

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError("Expected genuine and synthetic labels.")

    _feature_families(df)

    return df, {
        "sha256": actual,
        "matches_reference_sha256": matches,
        "shape": list(df.shape),
    }


def load_genuine_features(
    mailabs_path,
    ggmddc_path,
    *,
    allow_unverified=False,
    return_audit=False
):
    dm, audit_m = _load_reference(
        mailabs_path,
        MLAAD_REFERENCE_SHA256,
        MLAAD_REFERENCE_SHAPE,
        allow_unverified
    )

    dg, audit_g = _load_reference(
        ggmddc_path,
        GGMDDC_REFERENCE_SHA256,
        GGMDDC_REFERENCE_SHAPE,
        allow_unverified
    )

    if "model_name" not in dm.columns:
        raise ValueError("Missing MLAAD synthesis-system identifiers.")

    models = sorted(
        dm.loc[dm["label"] == 1, "model_name"]
        .dropna()
        .astype(str)
        .unique()
    )

    if audit_m["matches_reference_sha256"] and len(models) != N_LOGO_FOLDS:
        raise ValueError("Expected 55 MLAAD synthesis systems.")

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

    if return_audit:
        return df, len(dm), {
            "mlaad_mailabs": audit_m,
            "ggmddc": audit_g,
            "mlaad_synthesis_systems": models,
        }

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


def read_logo_auc(path, *, expected_systems=None, strict=False):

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

    data["family"] = data["family"].replace({"IF": "PR"})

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

        if (
            not np.all(np.isfinite(matrix))
            or np.any((matrix < 0) | (matrix > 1))
        ):

            raise ValueError(
                "Missing seed-level LOGO AUC values."
            )

        data["logo_auc"] = matrix.mean(axis=1)

    else:

        if strict and "held_out" in data:
            raise ValueError("Missing seed-level LOGO AUC values.")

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

        if data["held_out"].isna().any():
            raise ValueError("Missing held-out system identifiers.")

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

        if expected_systems is not None and any(
            set(map(str, group)) != set(expected_systems)
            for group in systems
        ):
            raise ValueError("LOGO systems do not match the MLAAD table.")

    else:

        if data["family"].duplicated().any():

            raise ValueError(
                "Missing held-out system identifiers in LOGO results."
            )

        if strict and "n_held_out" not in data:
            raise ValueError("LOGO summary must document the held-out count.")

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
    logo_results_path=None,
    *,
    logo_values=None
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

    df[["filepath", "language", "corpus"]].to_csv(
        tables_dir / "provenance_recording_manifest.csv",
        index=False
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

    if logo_values is not None or logo_results_path is not None:

        logo = (
            logo_values if logo_values is not None
            else read_logo_auc(logo_results_path)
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


def _logo_audit(path, source_sha256, allow_unverified):
    path = Path(path)
    root = path.parent.parent if path.parent.name == "tables" else path.parent
    linked = False

    for name in (
        "run_manifest_mlaad.json",
        "run_manifest.json",
        "RUN_COMPLETE.json",
        "RUN_COMPLETE_FINAL_CORRECTED.json",
    ):
        manifest = root / name

        if not manifest.is_file():
            continue

        meta = json.loads(manifest.read_text(encoding="utf-8"))
        recorded = (
            meta.get("feature_table_sha256")
            or meta.get("input_sha256")
            or meta.get("input_sha")
        )

        if recorded == source_sha256:
            linked = True
            break

    if not linked:
        message = "LOGO results cannot be linked to the supplied MLAAD feature table."

        if not allow_unverified:
            raise ValueError(message)

        warnings.warn(message)

    return {
        "sha256": _sha256_file(path),
        "linked_to_mlaad_feature_table": linked,
    }


def _bind_output_directory(out, audit):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run_manifest_provenance.json"
    root = Path(__file__).resolve().parent

    files = [
        Path(__file__).resolve(),
        root / "src" / "common.py",
        root / "src" / "features.py",
        root / "src" / "classifiers.py",
        root / "src" / "stats_geometry.py",
        root / "src" / "sq_pipeline.py",
    ]

    versions = {"python": sys.version.split()[0]}

    for package in (
        "numpy", "pandas", "scipy", "scikit-learn",
        "statsmodels", "shap", "librosa", "soundfile",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    identity = {
        "analysis_version": "provenance_v61",
        "inputs": audit,
        "code_sha256": {
            str(p.relative_to(root)): _sha256_file(p)
            for p in files
        },
        "runtime_versions": versions,
    }

    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))

        if previous != identity:
            raise ValueError(
                "Provenance inputs, code or runtime have changed. "
                "Use a new output directory."
            )

        return

    tables = out / "tables"

    if tables.is_dir() and any(p.is_file() for p in tables.rglob("*")):
        raise ValueError(
            "Unverified existing provenance outputs. Use a new output directory."
        )

    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n",
        encoding="utf-8"
    )
    tmp.replace(path)


def main():
    args = parse_args()

    data, n_per_corpus, audit = load_genuine_features(
        args.mailabs_features,
        args.ggmddc_features,
        allow_unverified=args.allow_unverified_inputs,
        return_audit=True
    )

    families = _feature_families(data)

    logo = None

    if args.logo_results is not None:
        audit["logo_results"] = _logo_audit(
            args.logo_results,
            audit["mlaad_mailabs"]["sha256"],
            args.allow_unverified_inputs
        )

        logo = read_logo_auc(
            args.logo_results,
            expected_systems=audit["mlaad_synthesis_systems"],
            strict=not args.allow_unverified_inputs
        )

    _bind_output_directory(args.output_dir.expanduser(), audit)

    print(f"Recordings per genuine corpus: {n_per_corpus:,}")

    run_provenance_control(
        data,
        families,
        args.output_dir,
        logo_values=logo
    )


if __name__ == "__main__":
    main()
