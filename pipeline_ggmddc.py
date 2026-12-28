import argparse
import hashlib
import json
import pickle
import random
import sys
from importlib.metadata import PackageNotFoundError, version
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import (
    get_logger,
    cprint,
    _seed,
    _stable_seed,
)

from src.features import (
    FAMILY_DIMS,
    families_from_columns,
    load_and_extract,
)

from src.sq_pipeline import (
    sq1,
    sq2,
    sq3_lolo,
    sq4,
    write_geometry_lolo_correlation,
)

logger = get_logger("pipeline_ggmddc")

SEED = 42
MAX_PER_CELL = 2000
MIN_FILES = 10
SAVE_INTERVAL = 100

EXPECTED_TOTAL = 62097

REFERENCE_FEATURE_FILENAME = "features_ggmddc_corrected_v6_1.pkl"
REFERENCE_FEATURE_SHA256 = (
    "0a4ac5a3837d3fb804d9eed6feff6615"
    "f0e39aaf1d117833fd03066b63cdf6db"
)
REFERENCE_SHAPE = (62097, 163)
EXTRACTION_VERSION = "ggmddc_features_155_v61"
REEXTRACTED_FILENAME = "features_ggmddc_v61_reextracted.pkl"
ANALYSIS_VERSION = "ggmddc_analysis_v61"

GGMDDC_LANGUAGES = [
    "arabic",
    "english",
    "french",
    "hindi",
    "mandarin",
    "portuguese",
    "russian",
    "sanskrit",
    "spanish",
    "vietnamese",
]

GGMDDC_SPLITS = [
    "Training",
    "Testing",
    "Validation"
]

LANG_PREFIX_MAP = {
    "sanskarit": "sanskrit",
    "vitnamese": "vietnamese",
    "portugese": "portuguese",
    "mandarin_chinese": "mandarin",
}

META_COLUMNS = [
    "filepath",
    "language",
    "label",
    "generator",
    "split"
]


def parse_args():

    parser = argparse.ArgumentParser(
        description="GGMDDC acoustic descriptor analysis."
    )

    parser.add_argument(
        "--ggmddc-root",
        type=Path
    )

    parser.add_argument(
        "--features",
        type=Path
    )

    parser.add_argument(
        "--manifest",
        type=Path
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--allow-different-subset",
        action="store_true"
    )

    parser.add_argument(
        "--allow-unverified-features",
        action="store_true",
        help="Allow feature tables not matching the reference SHA-256."
    )

    return parser.parse_args()


def _infer_language(filepath):

    fp = Path(filepath)

    for part in fp.parts[::-1][1:]:

        token = part.lower()
        token = LANG_PREFIX_MAP.get(token, token)

        if token in GGMDDC_LANGUAGES:
            return token

    stem = fp.stem.lower()

    for lang in GGMDDC_LANGUAGES:

        if stem.startswith(lang):
            return lang

    token = stem.split("_")[0]

    token = LANG_PREFIX_MAP.get(
        token,
        token
    )

    if token in GGMDDC_LANGUAGES:
        return token

    return "unknown"


def _audio_item(
    fp,
    language,
    label,
    generator,
    split
):
    return {
        "filepath": str(fp),
        "language": language,
        "label": label,
        "generator": generator,
        "split": split,
    }


def scan_ggmddc(ggmddc_root):

    root = Path(ggmddc_root).expanduser()

    if not root.is_dir():
        raise FileNotFoundError(root)

    items = []

    for split in GGMDDC_SPLITS:

        split_dir = root / split

        if not split_dir.is_dir():
            raise FileNotFoundError(split_dir)

        for class_dir in sorted(
            split_dir.iterdir()
        ):

            if not class_dir.is_dir():
                continue

            cname = class_dir.name.lower()

            if "real" in cname:

                label = 0
                gen = "real"

            elif "deepfake" in cname or "fake" in cname:

                label = 1
                gen = "hifigan"

            else:

                continue

            subdirs = [
                d for d in class_dir.iterdir()
                if d.is_dir()
            ]

            if subdirs:

                for lang_dir in sorted(subdirs):

                    lang = lang_dir.name.lower()

                    lang = LANG_PREFIX_MAP.get(
                        lang,
                        lang
                    )

                    if lang not in GGMDDC_LANGUAGES:

                        lang = _infer_language(
                            str(lang_dir)
                        )

                    files = (
                        list(lang_dir.rglob("*.wav"))
                        + list(lang_dir.rglob("*.flac"))
                    )

                    items.extend(
                        _audio_item(
                            fp,
                            lang,
                            label,
                            gen,
                            split
                        )
                        for fp in files
                    )

            else:

                files = (
                    list(class_dir.glob("*.wav"))
                    + list(class_dir.glob("*.flac"))
                )

                items.extend(
                    _audio_item(
                        fp,
                        _infer_language(fp),
                        label,
                        gen,
                        split
                    )
                    for fp in files
                )

    if not items:

        raise ValueError(
            "No GGMDDC audio recordings were found."
        )

    logger.info(
        f"Scanned recordings: {len(items):,}"
    )

    return items


def _subsample_items(
    items,
    max_per_cell=MAX_PER_CELL,
    min_files=MIN_FILES,
    seed=SEED
):
    rng = random.Random(seed)

    groups = defaultdict(list)

    for item in items:

        groups[(
            item["split"],
            item["language"],
            item["label"]
        )].append(item)

    selected = []

    for key, values in groups.items():

        if len(values) < min_files:

            logger.info(
                f"Excluded cell {key}: {len(values)} recordings"
            )

            continue

        values = values.copy()

        rng.shuffle(values)

        selected.extend(
            values[:max_per_cell]
        )

    n_unknown = sum(
        item["language"] == "unknown"
        for item in selected
    )

    if n_unknown:

        logger.warning(
            f"Excluded {n_unknown} recordings with unknown language."
        )

    selected = [
        item for item in selected
        if item["language"] in GGMDDC_LANGUAGES
    ]

    return _validate_selection(selected)


def _validate_selection(items):

    table = pd.DataFrame(
        items,
        columns=META_COLUMNS
    )

    if table.empty or table.isna().any().any():

        raise ValueError(
            "Missing audio selection or metadata."
        )

    if (
        table["filepath"]
        .astype(str)
        .str.strip()
        .eq("")
        .any()
    ):

        raise ValueError(
            "Empty audio path in selection."
        )

    if table["filepath"].duplicated().any():

        raise ValueError(
            "Duplicate audio paths in selection."
        )

    if set(table["label"].unique()) != {0, 1}:

        raise ValueError(
            "Both genuine and synthetic recordings are required."
        )

    if not set(
        table["language"]
    ).issubset(GGMDDC_LANGUAGES):

        raise ValueError(
            "Unexpected language in GGMDDC selection."
        )

    if not set(
        table["split"]
    ).issubset(GGMDDC_SPLITS):

        raise ValueError(
            "Unexpected original split in GGMDDC selection."
        )

    counts = table.groupby([
        "split",
        "language",
        "label"
    ]).size()

    if (counts > MAX_PER_CELL).any():

        raise ValueError(
            "Original split-language-class cap exceeded."
        )

    if set(
        table.loc[
            table["label"] == 1,
            "generator"
        ].unique()
    ) != {"hifigan"}:

        raise ValueError(
            "GGMDDC must contain one synthesis system: HiFi-GAN."
        )

    return table.to_dict("records")


def load_selection_manifest(path):

    table = pd.read_csv(
        path,
        dtype={
            "filepath": str,
            "language": str,
            "generator": str,
            "split": str
        }
    )

    if not set(
        META_COLUMNS
    ).issubset(table.columns):

        raise ValueError(
            "Missing selection manifest columns."
        )

    table["label"] = pd.to_numeric(
        table["label"],
        errors="raise"
    )

    return _validate_selection(
        table[META_COLUMNS].to_dict("records")
    )


def _atomic_pickle(data, path):

    tmp = path.with_name(
        path.name + ".tmp"
    )

    with tmp.open("wb") as f:

        pickle.dump(
            data,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    tmp.replace(path)


def _selection_key(items):

    data = {
        "version": EXTRACTION_VERSION,
        "extractor_sha256": _sha256_file(
            Path(__file__).resolve().parent / "src" / "features.py"
        ),
        "items": items
    }

    return hashlib.sha256(
        json.dumps(
            data,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()


def extract_features(
    audio_items,
    output_dir
):
    items = _validate_selection(audio_items)

    out = Path(output_dir)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    feat_file = out / REEXTRACTED_FILENAME

    if feat_file.exists():

        raise FileExistsError(
            f"Existing feature table: {feat_file}"
        )

    ckpt_file = (
        out
        / "checkpoints"
        / "extraction_ggmddc_v61.pkl"
    )

    ckpt_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(items).to_csv(
        out / "audio_selection_ggmddc.csv",
        index=False
    )

    key = _selection_key(items)

    processed = {}
    errors = {}

    if ckpt_file.exists():

        with ckpt_file.open("rb") as f:

            saved = pickle.load(f)

        if (
            not isinstance(saved, dict)
            or saved.get("key") != key
        ):

            raise ValueError(
                "Incompatible extraction checkpoint. "
                "Use a new output directory."
            )

        processed = saved["processed"]
        errors = saved["errors"]

    def save():

        _atomic_pickle({
            "key": key,
            "processed": processed,
            "errors": errors,
        }, ckpt_file)

    n_pending = 0

    for item in items:

        fp = item["filepath"]

        if fp in processed:
            continue

        try:

            feats = load_and_extract(fp)

            feats.update(item)

            processed[fp] = feats

            errors.pop(fp, None)

        except Exception as exc:

            errors[fp] = str(exc)

        n_pending += 1

        if n_pending % SAVE_INTERVAL == 0:

            save()

            logger.info(
                f"Extracted {len(processed):,}/{len(items):,}"
            )

    save()

    pd.DataFrame(
        [
            {"file": fp, "error": err}
            for fp, err in errors.items()
        ],
        columns=["file", "error"]
    ).to_csv(
        out / "extraction_errors.csv",
        index=False
    )

    rows = [
        processed[item["filepath"]]
        for item in items
        if item["filepath"] in processed
    ]

    if not rows:

        raise ValueError(
            "No audio features were extracted."
        )

    df = pd.DataFrame(rows)

    _atomic_pickle(df, feat_file)

    return df


def validate_features(
    df,
    strict=True
):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate column names in feature table.")

    if not set(
        META_COLUMNS
    ).issubset(df.columns):

        raise ValueError(
            "Feature table is missing sample metadata."
        )

    if df[META_COLUMNS].isna().any().any():

        raise ValueError(
            "Missing metadata in feature table."
        )

    if (
        df["filepath"]
        .astype(str)
        .str.strip()
        .eq("")
        .any()
    ):

        raise ValueError(
            "Empty filepath in feature table."
        )

    if df["filepath"].duplicated().any():

        raise ValueError(
            "Duplicate recording paths in feature table."
        )

    if set(df["label"].unique()) != {0, 1}:

        raise ValueError(
            "Expected both genuine and synthetic classes."
        )

    if (
        set(df["language"].unique())
        != set(GGMDDC_LANGUAGES)
    ):

        raise ValueError(
            "The ten GGMDDC languages must be represented."
        )

    if (
        set(df["split"].unique())
        != set(GGMDDC_SPLITS)
    ):

        raise ValueError(
            "All three original partitions must be represented."
        )

    if not (
        df.groupby("language")["label"]
        .nunique() == 2
    ).all():

        raise ValueError(
            "Every language must contain both classes."
        )

    counts = df.groupby([
        "split",
        "language",
        "label"
    ]).size()

    if (counts > MAX_PER_CELL).any():

        raise ValueError(
            "Original split-language-class cap exceeded."
        )

    real = df.loc[df["label"] == 0]
    fake = df.loc[df["label"] == 1]

    models = (
        fake["generator"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    models = (
        models
        .str.replace("-", "", regex=False)
        .str.replace("_", "", regex=False)
    )

    if (
        set(models.unique()) != {"hifigan"}
        or fake["generator"].nunique() != 1
    ):

        raise ValueError(
            "GGMDDC must contain one synthesis system: HiFi-GAN."
        )

    if "model_name" in df.columns:

        identifiers = (
            fake["model_name"]
            .dropna()
            .astype(str)
        )

        if (
            len(identifiers) != len(fake)
            or identifiers.nunique() != 1
        ):

            raise ValueError(
                "Inconsistent synthesis-system identifier."
            )

    families = families_from_columns(
        df.columns
    )

    dimensions = {
        f: len(cols)
        for f, cols in families.items()
    }

    if dimensions != FAMILY_DIMS:

        raise ValueError(
            f"Invalid descriptor dimensions: {dimensions}"
        )

    cols = [
        c for values in families.values()
        for c in values
    ]

    if len(set(cols)) != 155:

        raise ValueError(
            "Expected 155 distinct feature dimensions."
        )

    if not all(
        pd.api.types.is_numeric_dtype(df[c])
        for c in cols
    ):

        raise ValueError(
            "Acoustic descriptors must be numeric."
        )

    observed = {
        "total": len(df),
        "genuine": len(real),
        "synthetic": len(fake),
        "languages": df["language"].nunique(),
        "systems": 1,
        "original_splits": df["split"].nunique(),
    }

    if len(df) != EXPECTED_TOTAL:

        message = (
            f"Observed subset contains {len(df):,} recordings; "
            f"the article reports {EXPECTED_TOTAL:,}."
        )

        if strict:
            raise ValueError(message)

        logger.warning(message)

    return families, observed


def _sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def write_reproducibility_files(
    df,
    output_dir,
    feature_path,
    observed,
    feature_sha256
):
    out = Path(output_dir)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    cols = META_COLUMNS + (
        ["duration"] if "duration" in df
        else []
    )

    df[cols].to_csv(
        out / "feature_manifest_ggmddc.csv",
        index=False
    )

    with (
        out / "feature_table_sha256_ggmddc.txt"
    ).open("w", encoding="utf-8") as f:

        f.write(
            f"{feature_sha256}  "
            f"{Path(feature_path).name}\n"
        )

    pd.DataFrame([observed]).to_csv(
        out / "corpus_summary_ggmddc.csv",
        index=False
    )

    df.groupby([
        "split",
        "language",
        "label"
    ]).size().rename(
        "n_recordings"
    ).reset_index().to_csv(
        out / "corpus_cells_ggmddc.csv",
        index=False
    )

    folds = []
    members = []

    for lang in GGMDDC_LANGUAGES:

        test = df.loc[
            df["language"] == lang
        ]

        folds.append({
            "protocol": "LOLO",
            "held_out": lang,
            "fold_seed": _stable_seed(lang),
            "n_train": len(df) - len(test),
            "n_test": len(test),
            "n_test_real": int(
                (test["label"] == 0).sum()
            ),
            "n_test_fake": int(
                (test["label"] == 1).sum()
            ),
        })

        m = test[META_COLUMNS].copy()

        m.insert(0, "held_out", lang)
        m.insert(0, "protocol", "LOLO")

        members.append(m)

    pd.DataFrame(folds).to_csv(
        out / "fold_definitions_ggmddc.csv",
        index=False
    )

    pd.concat(
        members,
        ignore_index=True
    ).to_csv(
        out / "fold_test_members_ggmddc.csv",
        index=False
    )


def _check_feature_table(path, allow_unverified=False):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    actual = _sha256_file(path)
    matches_reference = actual == REFERENCE_FEATURE_SHA256

    if not matches_reference:
        message = (
            f"Feature table does not match the reference SHA-256: {path}. "
            f"Expected {REFERENCE_FEATURE_SHA256}; observed {actual}."
        )

        if not allow_unverified:
            raise ValueError(message)

        logger.warning(message)

    df = pd.read_pickle(path)

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if matches_reference and tuple(df.shape) != REFERENCE_SHAPE:
        raise ValueError(
            f"Reference table shape mismatch: {df.shape}; "
            f"expected {REFERENCE_SHAPE}."
        )

    return df, actual, matches_reference


def _runtime_versions():
    versions = {"python": sys.version.split()[0]}

    for package in (
        "numpy", "pandas", "scipy", "scikit-learn",
        "statsmodels", "shap", "librosa", "soundfile"
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    return versions


def _analysis_identity(feature_sha256, matches_reference):
    root = Path(__file__).resolve().parent

    files = [
        Path(__file__).resolve(),
        root / "src" / "common.py",
        root / "src" / "features.py",
        root / "src" / "classifiers.py",
        root / "src" / "stats_geometry.py",
        root / "src" / "sq_pipeline.py",
    ]

    return {
        "analysis_version": ANALYSIS_VERSION,
        "feature_table_sha256": feature_sha256,
        "matches_reference_sha256": matches_reference,
        "code_sha256": {
            str(path.relative_to(root)): _sha256_file(path)
            for path in files
        },
        "runtime_versions": _runtime_versions(),
    }


def _bind_analysis_directory(out, identity):
    path = out / "run_manifest_ggmddc.json"

    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))

        if previous != identity:
            raise ValueError(
                "Analysis inputs, code or runtime have changed. "
                "Use a new output directory."
            )

        return

    tables = out / "tables"
    checkpoints = out / "checkpoints"

    has_tables = tables.is_dir() and any(
        p.is_file() for p in tables.rglob("*")
    )

    has_analysis_checkpoints = checkpoints.is_dir() and any(
        p.is_file() and p.name != "extraction_ggmddc_v61.pkl"
        for p in checkpoints.rglob("*")
    )

    if has_tables or has_analysis_checkpoints:
        raise ValueError(
            "Unverified existing analysis outputs. "
            "Use a new output directory."
        )

    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n",
        encoding="utf-8"
    )
    tmp.replace(path)


def run(args):
    _seed(SEED)

    out = args.output_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    allow_unverified = (
        args.allow_unverified_features
        or args.allow_different_subset
    )

    reference = out / REFERENCE_FEATURE_FILENAME
    reextracted = out / REEXTRACTED_FILENAME

    if args.features is not None:
        feature_path = args.features.expanduser()

    elif args.manifest is not None or args.ggmddc_root is not None:
        if not allow_unverified:
            raise ValueError(
                "Re-extraction requires --allow-unverified-features. "
                "For article reproduction, provide the reference V6.1 table "
                "with --features."
            )

        if args.manifest is not None:
            items = load_selection_manifest(
                args.manifest.expanduser()
            )
        else:
            items = _subsample_items(
                scan_ggmddc(args.ggmddc_root)
            )

        if reextracted.is_file():
            raise FileExistsError(
                f"Existing feature table: {reextracted}. "
                "Use --features to analyse it or choose a new output directory."
            )

        extract_features(items, out)
        feature_path = reextracted

    elif reference.is_file():
        feature_path = reference

    elif allow_unverified and reextracted.is_file():
        feature_path = reextracted

    else:
        raise ValueError(
            f"Provide --features pointing to {REFERENCE_FEATURE_FILENAME}. "
            "Re-extraction requires --allow-unverified-features "
            "and --manifest or --ggmddc-root."
        )

    df, feature_sha256, matches_reference = _check_feature_table(
        feature_path, allow_unverified=allow_unverified
    )

    if "language" not in df.columns:
        raise ValueError("Missing language metadata.")

    unknown = df["language"].eq("unknown")

    if unknown.any():
        if matches_reference or not allow_unverified:
            raise ValueError("Unknown language in reference feature table.")

        logger.warning(
            f"Excluded {int(unknown.sum())} recordings with unknown language."
        )
        df = df.loc[~unknown].copy()

    df = df.reset_index(drop=True)

    families, observed = validate_features(
        df,
        strict=not args.allow_different_subset
    )

    identity = _analysis_identity(feature_sha256, matches_reference)
    _bind_analysis_directory(out, identity)

    write_reproducibility_files(
        df,
        out,
        feature_path,
        observed,
        feature_sha256
    )

    cprint(f"Feature table SHA-256: {feature_sha256}")
    cprint(
        "Reference feature table: "
        + ("verified" if matches_reference else "not verified")
    )

    cprint(
        f"Dataset: {len(df):,} observations; {observed}"
    )

    cprint(
        f"Families: {list(families)}; dimensions: 155"
    )

    tables_dir = out / "tables"
    ckpt_dir = out / "checkpoints"

    dsq1 = sq1(
        df,
        families,
        tables_dir,
        GGMDDC_LANGUAGES,
        out_name="SQ1_representation_space_ggmddc.csv"
    )

    cprint(
        dsq1[[
            "family",
            "H_mean",
            "H_cv",
            "cohens_d",
            "n_direction_reversals",
            "eta2_real",
            "eta2_fake",
            "ratio_fr",
        ]].to_string(index=False)
    )

    dsq2 = sq2(
        df,
        families,
        tables_dir,
        GGMDDC_LANGUAGES,
        out_name="SQ2_invariance_ggmddc.csv"
    )

    cprint(
        dsq2[[
            "family",
            "rb",
            "eta2_kw_fake",
            "eta2_kw_real",
            "p_mw_corrected",
            "p_kwf_corrected",
            "p_kwr_corrected",
            "language_independent",
        ]].to_string(index=False)
    )

    dlolo = sq3_lolo(
        df,
        families,
        tables_dir,
        ckpt_dir,
        GGMDDC_LANGUAGES,
        out_name="SQ3_lolo_ggmddc.csv",
        ckpt_name="lolo_ggmddc.pkl",
        run_lr=False
    )

    write_geometry_lolo_correlation(
        dsq1,
        dlolo,
        tables_dir,
        out_name="SQ3_geometry_lolo_correlation_ggmddc.csv"
    )

    sq4(
        df,
        families,
        tables_dir,
        ckpt_dir,
        GGMDDC_LANGUAGES,
        protocol="lolo",
        out_name="SQ4_shap_lolo_ggmddc.csv",
        ckpt_name="shap_lolo_ggmddc_ckpt.pkl"
    )

    cprint(f"Results: {tables_dir}")


if __name__ == "__main__":

    run(parse_args())

