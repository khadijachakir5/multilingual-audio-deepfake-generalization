
import numpy as np
from scipy.stats import rankdata

N_PERMUTATIONS = 999
SEED = 0
MIN_SAMPLES_GEOMETRY = 5


def _finite_values(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _valid_labels(x):
    x = np.asarray(x, dtype=str)
    return ~np.isin(
        np.char.lower(np.char.strip(x)),
        ["", "nan", "none", "<na>", "unknown"]
    )


def _cohen(a, b):
    a, b = _finite_values(a), _finite_values(b)

    if len(a) < 2 or len(b) < 2:
        return np.nan

    sp2 = (
        (len(a) - 1) * np.var(a, ddof=1)
        + (len(b) - 1) * np.var(b, ddof=1)
    ) / (len(a) + len(b) - 2)

    return (
        float((a.mean() - b.mean()) / np.sqrt(sp2))
        if sp2 > 1e-20 else np.nan
    )


def _hellinger(p, q):
    p, q = _finite_values(p), _finite_values(q)

    if min(len(p), len(q)) < MIN_SAMPLES_GEOMETRY:
        return np.nan

    lo, hi = np.percentile(
        np.concatenate([p, q]), [1, 99]
    )

    if hi - lo < 1e-10:
        return 0.0

    nb = max(
        30,
        int(np.floor(np.sqrt(min(len(p), len(q)))))
    )

    bins = np.linspace(lo, hi, nb + 1)

    hp = np.histogram(p, bins=bins)[0].astype(float)
    hq = np.histogram(q, bins=bins)[0].astype(float)

    if hp.sum() == 0 or hq.sum() == 0:
        return np.nan

    hp /= hp.sum()
    hq /= hq.sum()

    return float(
        np.linalg.norm(np.sqrt(hp) - np.sqrt(hq))
        / np.sqrt(2)
    )


def _factorize(labels):
    levels, codes = np.unique(
        labels, return_inverse=True
    )
    return levels, codes


def _rank_ss(ranks, codes):
    counts = np.bincount(codes)
    sums = np.bincount(codes, weights=ranks)

    occupied = counts > 0
    means = sums[occupied] / counts[occupied]

    return float(np.sum(
        counts[occupied] * (means - ranks.mean()) ** 2
    ))


def _rank_total(ranks):
    return float(np.sum(
        (ranks - ranks.mean()) ** 2
    ))


def _cell_codes(la, ge):
    languages, li = _factorize(la)
    systems, gi = _factorize(ge)

    pairs = np.column_stack((li, gi))

    cells, ci = np.unique(
        pairs,
        axis=0,
        return_inverse=True
    )

    return languages, systems, cells, ci


def _clean_joint(v, la, ge):
    v = np.asarray(v, dtype=float)
    la = np.asarray(la, dtype=str)
    ge = np.asarray(ge, dtype=str)

    if not (
        v.ndim == la.ndim == ge.ndim == 1
        and len(v) == len(la) == len(ge)
    ):
        raise ValueError(
            "Scores, languages and systems must be aligned 1D arrays."
        )

    keep = (
        np.isfinite(v)
        & _valid_labels(la)
        & _valid_labels(ge)
    )

    return v[keep], la[keep], ge[keep]


def _srh_fake(v, la, ge):
    v, la, ge = _clean_joint(v, la, ge)

    result = {
        "eta2_lang": np.nan,
        "eta2_system": np.nan,
        "eta2_cell": np.nan,
        "eta2_system_within_lang": np.nan,
        "n_obs": len(v),
        "n_languages": len(np.unique(la)),
        "n_systems": len(np.unique(ge)),
        "n_cells": 0,
    }

    if len(v) < 2:
        return result

    languages, systems, cells, ci = _cell_codes(la, ge)

    result["n_cells"] = len(cells)

    if len(systems) < 2:
        return result

    ranks = rankdata(
        v, method="average"
    ).astype(float)

    total = _rank_total(ranks)

    if total <= 1e-10:
        return result

    _, li = _factorize(la)
    _, gi = _factorize(ge)

    ss_l = _rank_ss(ranks, li)
    ss_s = _rank_ss(ranks, gi)
    ss_c = _rank_ss(ranks, ci)

    result.update({
        "eta2_lang": ss_l / total,
        "eta2_system": ss_s / total,
        "eta2_cell": ss_c / total,
        "eta2_system_within_lang":
            max(ss_c - ss_l, 0.0) / total,
    })

    return result


def _srh_classwise(v, la, lb):
    v = np.asarray(v, dtype=float)
    la = np.asarray(la, dtype=str)
    lb = np.asarray(lb)

    if not (
        v.ndim == la.ndim == lb.ndim == 1
        and len(v) == len(la) == len(lb)
    ):
        raise ValueError(
            "Scores, languages and class labels must be aligned 1D arrays."
        )

    result = {
        "eta2_real": np.nan,
        "eta2_fake": np.nan,
        "ratio_fr": np.nan
    }

    for cv, cn in [(0, "real"), (1, "fake")]:

        keep = (
            (lb == cv)
            & np.isfinite(v)
            & _valid_labels(la)
        )

        vv, ll = v[keep], la[keep]

        if len(vv) < 2 or len(np.unique(ll)) < 2:
            continue

        ranks = rankdata(
            vv, method="average"
        ).astype(float)

        total = _rank_total(ranks)

        if total <= 1e-10:
            continue

        _, codes = _factorize(ll)

        result[f"eta2_{cn}"] = (
            _rank_ss(ranks, codes) / total
        )

    er = result["eta2_real"]
    ef = result["eta2_fake"]

    if (
        np.isfinite(er)
        and np.isfinite(ef)
        and er > 1e-10
    ):
        result["ratio_fr"] = ef / er

    return result


def _crosslingual_subset(v, la, ge):
    systems, system_codes = _factorize(ge)

    _, language_codes = _factorize(la)

    pairs = np.unique(
        np.column_stack(
            (system_codes, language_codes)
        ),
        axis=0
    )

    counts = np.bincount(
        pairs[:, 0],
        minlength=len(systems)
    )

    keep = counts[system_codes] >= 2

    return v[keep], la[keep], ge[keep]


def _additive_basis(
    cells,
    counts,
    n_languages,
    n_systems
):
    n_cells = len(cells)

    design = np.zeros(
        (n_cells, n_languages + n_systems),
        dtype=float
    )

    row = np.arange(n_cells)

    design[row, cells[:, 0]] = 1.0

    design[
        row,
        n_languages + cells[:, 1]
    ] = 1.0

    root_counts = np.sqrt(counts)

    weighted = design * root_counts[:, None]

    u, sing, _ = np.linalg.svd(
        weighted,
        full_matrices=False
    )

    tol = (
        np.finfo(float).eps
        * max(weighted.shape)
        * sing[0]
    )

    rank = int(np.sum(sing > tol))

    return u[:, :rank], root_counts, rank


def _nonadd_ss(
    y,
    ci,
    root_counts,
    basis
):
    cell_sums = np.bincount(
        ci,
        weights=y,
        minlength=len(root_counts)
    )

    weighted_means = cell_sums / root_counts

    residual = (
        weighted_means
        - basis @ (basis.T @ weighted_means)
    )

    return float(np.sum(residual ** 2))


def _interaction_test(
    v_fake,
    la_fake,
    ge_fake
):
    v, la, ge = _clean_joint(
        v_fake,
        la_fake,
        ge_fake
    )

    v, la, ge = _crosslingual_subset(v, la, ge)

    result = {
        "eta2_nonadd": np.nan,
        "p_nonadd": np.nan,
        "n_obs": len(v),
        "n_languages": len(np.unique(la)),
        "n_systems": len(np.unique(ge)),
        "n_cells": 0,
        "df_nonadd": 0,
    }

    if len(v) < 2 or len(np.unique(ge)) < 2:
        return result

    languages, systems, cells, ci = (
        _cell_codes(la, ge)
    )

    counts = np.bincount(
        ci,
        minlength=len(cells)
    )

    basis, root_counts, rank = _additive_basis(
        cells,
        counts,
        len(languages),
        len(systems)
    )

    df = len(cells) - rank

    result["n_cells"] = len(cells)
    result["df_nonadd"] = df

    if df <= 0:
        return result

    ranks = rankdata(
        v, method="average"
    ).astype(float)

    ranks -= ranks.mean()

    total = _rank_total(ranks)

    if total <= 1e-10:
        return result

    cell_sums = np.bincount(
        ci,
        weights=ranks,
        minlength=len(cells)
    )

    weighted_means = cell_sums / root_counts

    fitted_cell = (
        basis @ (basis.T @ weighted_means)
    ) / root_counts

    fitted = fitted_cell[ci]

    residuals = ranks - fitted

    obs = _nonadd_ss(
        ranks,
        ci,
        root_counts,
        basis
    ) / total

    rng = np.random.default_rng(SEED)

    count = 0

    for _ in range(N_PERMUTATIONS):

        y_perm = fitted + rng.permutation(residuals)

        total_perm = _rank_total(y_perm)

        stat = (
            _nonadd_ss(
                y_perm,
                ci,
                root_counts,
                basis
            ) / total_perm
            if total_perm > 1e-10 else 0.0
        )

        if stat >= obs - 1e-12:
            count += 1

    result.update({
        "eta2_nonadd": float(obs),
        "p_nonadd": float(
            (count + 1) / (N_PERMUTATIONS + 1)
        ),
    })

    return result


def bh_correct_interactions(p_values):
    p = np.array(
        [np.nan if v is None else v for v in p_values],
        dtype=float
    )

    corrected = np.full(
        p.shape, np.nan, dtype=float
    )

    valid = np.isfinite(p)

    if np.any(valid):

        values = p[valid]

        if np.any((values < 0) | (values > 1)):
            raise ValueError(
                "P-values must lie between 0 and 1."
            )

        order = np.argsort(values)

        m = len(values)

        adjusted = (
            values[order]
            * m
            / np.arange(1, m + 1)
        )

        adjusted = np.minimum.accumulate(
            adjusted[::-1]
        )[::-1]

        restored = np.empty(m, dtype=float)

        restored[order] = np.minimum(
            adjusted, 1.0
        )

        corrected[valid] = restored

    return corrected.tolist()
