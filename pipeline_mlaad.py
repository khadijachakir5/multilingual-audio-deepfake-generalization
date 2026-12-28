import argparse
import hashlib
import json
import pickle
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
    sq3_logo,
    compute_delta,
    sq4,
    write_geometry_lolo_correlation,
)

logger = get_logger("pipeline_mlaad")

SEED = 42
MAX_REAL_PER_LANG = 2000
MIN_GEN_FILES = 50
SAVE_INTERVAL = 100

MLAAD_LANGUAGES = [
    "de", "en", "es", "fr",
    "it", "pl", "ru", "uk"
]

MAILABS_MAP = {
    "de_DE": "de",
    "en_US": "en",
    "en_UK": "en",
    "es_ES": "es",
    "fr_FR": "fr",
    "it_IT": "it",
    "pl_PL": "pl",
    "ru_RU": "ru",
    "uk_UK": "uk",
}

META_COLUMNS = [
    "filepath",
    "language",
    "label",
    "generator",
    "model_name"
]

EXPECTED_REAL = 15791
EXPECTED_FAKE = 83001
EXPECTED_SYSTEMS = 55
EXPECTED_CROSSLINGUAL_SYSTEMS = 6
EXPECTED_CROSSLINGUAL_RECORDINGS = 34652

REFERENCE_FEATURE_FILENAME = "features_mlaad_corrected_v6_1.pkl"
REFERENCE_FEATURE_SHA256 = (
    "18050ae10dfe0aef7df56c417e8ea581"
    "b6709aa92d1b8b21a1c8709f5b2f6caf"
)
REFERENCE_SHAPE = (98792, 163)
EXTRACTION_VERSION = "mlaad_features_155_v61"
REEXTRACTED_FILENAME = "features_mlaad_v61_reextracted.pkl"
ANALYSIS_VERSION = "mlaad_analysis_v61"


def parse_args():

    parser = argparse.ArgumentParser(
        description="MLAAD v5 and M-AILABS acoustic descriptor analysis."
    )

    parser.add_argument(
        "--mlaad-root",
        type=Path
    )

    parser.add_argument(
        "--mailabs-root",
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


def _real_item(fp, language):

    return {
        "filepath": str(fp),
        "language": language,
        "label": 0,
        "generator": "real",
        "model_name": "real"
    }


def _synthetic_item(
    fp,
    language,
    generator,
    model
):
    return {
        "filepath": str(fp),
        "language": language,
        "label": 1,
        "generator": generator,
        "model_name": model
    }


def scan_datasets(
    mlaad_root,
    mailabs_root
):
    mlaad = Path(mlaad_root).expanduser()
    mailabs = Path(mailabs_root).expanduser()

    if not mlaad.is_dir() or not mailabs.is_dir():

        raise FileNotFoundError(
            "MLAAD and M-AILABS root directories are required."
        )

    items = []

    real_by_lang = defaultdict(list)

    for lang_dir in sorted(mailabs.iterdir()):

        if not lang_dir.is_dir():
            continue

        code = MAILABS_MAP.get(lang_dir.name)

        if code is None:
            continue

        for wav in lang_dir.rglob("*.wav"):

            real_by_lang[code].append(
                str(wav)
            )

    rng = np.random.default_rng(SEED)

    for lang, paths in real_by_lang.items():

        selected = (
            rng.choice(
                paths,
                MAX_REAL_PER_LANG,
                replace=False
            ).tolist()
            if len(paths) > MAX_REAL_PER_LANG
            else paths
        )

        items.extend(
            _real_item(fp, lang)
            for fp in selected
        )

    for lang in MLAAD_LANGUAGES:

        lang_dir = mlaad / lang

        if not lang_dir.is_dir():

            logger.warning(
                f"Missing MLAAD language: {lang}"
            )

            continue

        for gen_dir in sorted(lang_dir.iterdir()):

            if not gen_dir.is_dir():
                continue

            generator = f"{lang}/{gen_dir.name}"

            meta_path = gen_dir / "meta.csv"

            if meta_path.is_file():

                meta = pd.read_csv(
                    meta_path,
                    sep="|",
                    on_bad_lines="skip"
                )

                if "path" not in meta.columns:

                    raise ValueError(
                        f"Missing path column: {meta_path}"
                    )

                if len(meta) < MIN_GEN_FILES:
                    continue

                gen_col = next((
                    c for c in (
                        "model_name",
                        "model",
                        "generator"
                    )
                    if c in meta.columns
                ), None)

                if gen_col is None:

                    model = gen_dir.name

                else:

                    names = (
                        meta[gen_col]
                        .dropna()
                        .astype(str)
                        .str.strip()
                    )

                    names = names[
                        names != ""
                    ].unique()

                    if (
                        len(names) != 1
                        or meta[gen_col].isna().any()
                    ):

                        raise ValueError(
                            f"Ambiguous system identifier: {meta_path}"
                        )

                    model = names[0]

                for value in meta["path"]:

                    if (
                        pd.isna(value)
                        or not str(value).strip()
                    ):

                        logger.warning(
                            f"Empty audio path: {meta_path}"
                        )

                        continue

                    p = Path(str(value))

                    fp = (
                        p if p.is_absolute()
                        else gen_dir / p
                    )

                    if not fp.is_file():

                        fp = gen_dir / p.name

                    items.append(
                        _synthetic_item(
                            fp,
                            lang,
                            generator,
                            model
                        )
                    )

            else:

                wavs = (
                    list(gen_dir.glob("*.wav"))
                    + list(gen_dir.glob("*.flac"))
                )

                if len(wavs) < MIN_GEN_FILES:
                    continue

                items.extend(
                    _synthetic_item(
                        wav,
                        lang,
                        generator,
                        gen_dir.name
                    )
                    for wav in wavs
                )

    return _validate_selection(items)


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
    ).issubset(MLAAD_LANGUAGES):

        raise ValueError(
            "Unexpected language in MLAAD selection."
        )

    return table.to_dict("records")


def load_selection_manifest(path):

    table = pd.read_csv(
        path,
        dtype={
            "filepath": str,
            "language": str,
            "generator": str,
            "model_name": str,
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
        "items": items,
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
        / "extraction_mlaad_v61.pkl"
    )

    ckpt_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(items).to_csv(
        out / "audio_selection_mlaad.csv",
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
        != set(MLAAD_LANGUAGES)
    ):

        raise ValueError(
            "The eight MLAAD languages must be represented."
        )

    if not (
        df.groupby("language")["label"]
        .nunique() == 2
    ).all():

        raise ValueError(
            "Every language must contain both classes."
        )

    real = df.loc[df["label"] == 0]
    fake = df.loc[df["label"] == 1]

    if (
        fake["model_name"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["", "real", "unknown", "nan", "none"])
        .any()
    ):

        raise ValueError(
            "Invalid synthesis-system identifier."
        )

    counts = real.groupby("language").size()

    if (counts > MAX_REAL_PER_LANG).any():

        raise ValueError(
            "M-AILABS language cap exceeded."
        )

    families = families_from_columns(df.columns)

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

    crosslingual = fake.groupby(
        "model_name"
    )["language"].nunique()

    crosslingual = crosslingual[
        crosslingual >= 2
    ].index

    observed = {
        "genuine": len(real),
        "synthetic": len(fake),
        "systems": fake["model_name"].nunique(),
        "crosslingual_systems": len(crosslingual),
        "crosslingual_recordings": int(
            fake["model_name"].isin(crosslingual).sum()
        ),
    }

    expected = {
        "genuine": EXPECTED_REAL,
        "synthetic": EXPECTED_FAKE,
        "systems": EXPECTED_SYSTEMS,
        "crosslingual_systems": EXPECTED_CROSSLINGUAL_SYSTEMS,
        "crosslingual_recordings": EXPECTED_CROSSLINGUAL_RECORDINGS,
    }

    if observed != expected:

        message = (
            f"Observed corpus differs from the article: "
            f"{observed}; expected: {expected}"
        )

        if strict:
            raise ValueError(message)

        logger.warning(message)

    return (
        families,
        observed,
        sorted(fake["model_name"].unique())
    )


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
        out / "feature_manifest_mlaad.csv",
        index=False
    )

    with (
        out / "feature_table_sha256_mlaad.txt"
    ).open("w", encoding="utf-8") as f:

        f.write(
            f"{feature_sha256}  "
            f"{Path(feature_path).name}\n"
        )

    pd.DataFrame([observed]).to_csv(
        out / "corpus_summary_mlaad.csv",
        index=False
    )

    df.groupby([
        "language",
        "label",
        "model_name"
    ]).size().rename(
        "n_recordings"
    ).reset_index().to_csv(
        out / "corpus_cells_mlaad.csv",
        index=False
    )

    folds = []
    members = []

    def add_fold(protocol, held, test):

        folds.append({
            "protocol": protocol,
            "held_out": held,
            "fold_seed": _stable_seed(held),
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

        m.insert(0, "held_out", held)
        m.insert(0, "protocol", protocol)

        members.append(m)

    for lang in MLAAD_LANGUAGES:

        add_fold(
            "LOLO",
            lang,
            df.loc[df["language"] == lang]
        )

    real = df.loc[df["label"] == 0]
    fake = df.loc[df["label"] == 1]

    for model in sorted(
        fake["model_name"].unique()
    ):

        test_fake = fake.loc[
            fake["model_name"] == model
        ]

        n = min(
            len(test_fake),
            len(real)
        )

        if n == len(real):

            raise ValueError(
                f"No genuine training data remain for LOGO: {model}"
            )

        test_real = real.sample(
            n=n,
            random_state=_stable_seed(model)
        )

        test = pd.concat(
            [test_fake, test_real],
            ignore_index=True
        )

        add_fold(
            "LOGO",
            model,
            test
        )

    pd.DataFrame(folds).to_csv(
        out / "fold_definitions_mlaad.csv",
        index=False
    )

    pd.concat(
        members,
        ignore_index=True
    ).to_csv(
        out / "fold_test_members_mlaad.csv",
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
    path = out / "run_manifest_mlaad.json"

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
        p.is_file() and p.name != "extraction_mlaad_v61.pkl"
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

    elif args.manifest is not None or (
        args.mlaad_root is not None or args.mailabs_root is not None
    ):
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
            if args.mlaad_root is None or args.mailabs_root is None:
                raise ValueError("Both corpus roots are required.")

            items = scan_datasets(args.mlaad_root, args.mailabs_root)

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
            "and --manifest or both corpus roots."
        )

    df, feature_sha256, matches_reference = _check_feature_table(
        feature_path, allow_unverified=allow_unverified
    )

    df = df.reset_index(drop=True)

    families, observed, models = validate_features(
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
        MLAAD_LANGUAGES,
        out_name="SQ1_representation_space.csv"
    )

    cprint(
        dsq1[[
            "family",
            "H_mean",
            "H_cv",
            "cohens_d",
            "n_direction_reversals",
            "eta2_lang",
            "eta2_system_within_lang",
            "eta2_cell",
            "eta2_nonadd",
            "p_nonadd_bh",
        ]].to_string(index=False)
    )

    dsq2 = sq2(
        df,
        families,
        tables_dir,
        MLAAD_LANGUAGES,
        out_name="SQ2_invariance.csv"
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
        MLAAD_LANGUAGES,
        out_name="SQ3_lolo_mlaad.csv",
        ckpt_name="lolo_mlaad.pkl",
        run_lr=False
    )

    dlogo = sq3_logo(
        df,
        families,
        tables_dir,
        ckpt_dir,
        out_name="SQ3_logo_mlaad.csv",
        ckpt_name="logo_mlaad.pkl"
    )

    write_geometry_lolo_correlation(
        dsq1,
        dlolo,
        tables_dir,
        out_name="SQ3_geometry_lolo_correlation_mlaad.csv"
    )

    compute_delta(
        dlolo,
        dlogo,
        tables_dir,
        out_name="SQ3_delta.csv"
    )

    sq4(
        df,
        families,
        tables_dir,
        ckpt_dir,
        MLAAD_LANGUAGES,
        protocol="lolo",
        out_name="SQ4_shap_lolo.csv",
        ckpt_name="shap_lolo_ckpt.pkl"
    )

    if dlogo is not None and not dlogo.empty:

        sq4(
            df,
            families,
            tables_dir,
            ckpt_dir,
            models,
            protocol="logo",
            out_name="SQ4_shap_logo.csv",
            ckpt_name="shap_logo_ckpt.pkl",
            model_name_col="model_name"
        )

    cprint(f"Results: {tables_dir}")


if __name__ == "__main__":

    run(parse_args())

