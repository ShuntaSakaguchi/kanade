"""Estimate Kanade loss weights from observed labels."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp

from .kanade_module import _is_obsm_target, _obsm_target_values


def _categorical_c(
    y,
    k,
    target,
    rng,
    n_samples=8192,
    n_layouts=3,
):
    # Empirical class probabilities and entropy
    p = y.value_counts(normalize=True, sort=False)
    p = p[p > 0].to_numpy(dtype=float)

    h = float(-np.dot(p, np.log(p)))

    if h <= 0:
        raise ValueError(
            "A categorical label needs at least two observed classes."
        )

    n_classes = len(p)

    # Effective dimensions for class separation
    d = min(k, n_classes - 1)

    c_estimates = []

    for _ in range(n_layouts):

        # Place class centers in the latent space
        if n_classes <= k + 1:

            # Regular simplex
            u, _, _ = np.linalg.svd(
                np.eye(n_classes) - 1 / n_classes
            )
            centers = u[:, :d]

        else:

            # Random spherical arrangement
            centers = rng.normal(size=(n_classes, d))

            if d > 1:
                centers /= np.linalg.norm(
                    centers, axis=1, keepdims=True
                )

        # Weighted centering and normalization
        centers -= p @ centers

        centers *= np.sqrt(
            d / (p @ np.sum(centers**2, axis=1))
        )

        # Fixed Monte Carlo samples
        idx = rng.choice(
            n_classes,
            size=n_samples,
            p=p,
        )

        noise = rng.normal(size=(n_samples, d))

        norm2 = np.sum(centers**2, axis=1)
        logp = np.log(p)

        def stats(s):

            entropy = 0.0
            mmse = 0.0

            for start in range(0, n_samples, 512):

                sl = slice(start, start + 512)

                z = (
                    np.sqrt(s) * centers[idx[sl]]
                    + noise[sl]
                )

                # Posterior class probabilities
                logits = (
                    np.sqrt(s) * (z @ centers.T)
                    - 0.5 * s * norm2
                    + logp
                )

                log_prob = logits - logsumexp(
                    logits,
                    axis=1,
                    keepdims=True,
                )

                prob = np.exp(log_prob)

                # Conditional entropy H(Y|Z)
                entropy -= np.sum(prob * log_prob)

                # Posterior variance of class centers
                mmse += np.sum(
                    prob @ norm2
                    - np.sum(
                        (prob @ centers)**2,
                        axis=1,
                    )
                )

            information_fraction = (
                1 - entropy / (n_samples * h)
            )

            return information_fraction, mmse / n_samples

        # Find SNR satisfying the target information fraction
        upper = 1.0

        while stats(upper)[0] < target:

            upper *= 2

            if upper > 1e6:
                raise RuntimeError(
                    "Could not reach target information fraction."
                )

        s = brentq(
            lambda s: stats(s)[0] - target,
            0.0,
            upper,
        )

        _, mmse = stats(s)

        if mmse <= 0:
            raise RuntimeError("Nonpositive numerical MMSE.")

        # c = (1 / k) * dKL / dr
        c = d * h / (k * (1 + s) * mmse)

        c_estimates.append(c)

    return h, float(np.median(c_estimates))


def _vector_regression_c(values, col, k, target):
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{col}: missing or nonfinite labels.")

    centered = values.astype(np.float64)
    centered -= centered.mean(axis=0)
    variances = np.linalg.svd(centered, compute_uv=False)**2 / len(values)
    scale = float(variances.sum())
    if scale <= 0:
        raise ValueError(f"{col}: zero label variance.")

    # Gaussian rate-distortion under squared Euclidean loss. The
    # distortion at water level theta is sum(min(variance, theta)).
    fractions = variances / scale
    theta = brentq(
        lambda theta: np.minimum(fractions, theta).sum() - (1 - target),
        0.0,
        fractions.max(),
        xtol=np.finfo(float).tiny,
    )
    return scale, 1 / (2 * k * theta)


def recommend_loss_weights(
    adata,
    supervised_columns,
    batch_column,
    supervised_dim,
    predictor_type=None,
    batch_dim=10,
    betas=(1, 2, 5, 10, 20, 50),
    target_supervised=0.99,
    target_batch=0.90,
    common_c=True,
    n_samples=8192,
    n_layouts=3,
    seed=0,
):

    """Estimate loss weights for each beta using all observations.

    Supervised targets found only in `adata.obsm` are treated as vector
    regression, as in Kanade. Their scale is the sum of component variances,
    and `target_supervised` is the desired fraction of that variance
    explained under a Gaussian rate-distortion approximation.

    With `common_c=True`, all supervised predictors share the largest
    supervised classifier coefficient, or the largest regression
    coefficient when there are no supervised classifiers.

    Returns
    -------
    table : pandas.DataFrame
        Recommended predictor weights indexed by beta, with the batch column last.
    kwargs : dict
        Loss configuration for each beta, ready to pass as `kwargs_loss_fn`.
    info : pandas.DataFrame
        Per-column scales, estimated coefficients, and weight-to-beta ratios.
    """
    # Match the input conventions of Kanade
    if isinstance(supervised_columns, str):
        supervised_columns = [supervised_columns]

    if isinstance(supervised_dim, (int, np.integer)):
        supervised_dim = (
            [supervised_dim] * len(supervised_columns)
        )

    if predictor_type is None:
        predictor_type = ["c"] * len(supervised_columns)

    elif isinstance(predictor_type, str):
        predictor_type = (
            [predictor_type] * len(supervised_columns)
        )

    if not (
        len(supervised_columns)
        == len(supervised_dim)
        == len(predictor_type)
    ):
        raise ValueError(
            "supervised_columns, supervised_dim and "
            "predictor_type must have the same length."
        )

    if not 0 < target_supervised < 1:
        raise ValueError("Invalid target_supervised.")

    if not 0 < target_batch < 1:
        raise ValueError("Invalid target_batch.")

    if any(
        not isinstance(count, (int, np.integer)) or count < 1
        for count in (n_samples, n_layouts)
    ):
        raise ValueError(
            "n_samples and n_layouts must be positive integers."
        )

    betas = np.atleast_1d(betas).astype(float)
    if betas.ndim != 1 or betas.size == 0:
        raise ValueError("betas must be a scalar or a nonempty sequence.")

    if not np.all(np.isfinite(betas) & (betas > 0)):
        raise ValueError("betas must be positive and finite.")

    rng = np.random.default_rng(seed)

    rows = []

    # Predictor configurations
    configs = [
        (col, k, ptype, "supervised", target_supervised)
        for col, k, ptype in zip(
            supervised_columns,
            supervised_dim,
            predictor_type,
        )
    ]

    configs.append(
        (batch_column, batch_dim, "c", "batch", target_batch)
    )

    # Estimate c for each predictor
    for col, k, ptype, role, target in configs:

        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError(
                f"{col}: latent dimension must be a positive integer."
            )

        ptype = ptype.lower()
        if ptype not in ("c", "classifier", "r", "regressor"):
            raise ValueError(f"Unknown predictor_type: {ptype}")

        is_vector = role == "supervised" and _is_obsm_target(adata, col)
        is_classifier = not is_vector and ptype in ("c", "classifier")
        if is_vector:
            scale, c = _vector_regression_c(
                _obsm_target_values(adata, col), col, k, target
            )

        else:
            y = adata.obs[col]
            if y.isna().any():
                raise ValueError(f"{col}: missing labels.")

            if is_classifier:
                scale, c = _categorical_c(
                    y=y,
                    k=k,
                    target=target,
                    rng=rng,
                    n_samples=n_samples,
                    n_layouts=n_layouts,
                )
            else:
                values = pd.to_numeric(y).to_numpy(dtype=float)
                scale = float(np.var(values))
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError(f"{col}: invalid or zero label variance.")
                c = 1 / (2 * k * (1 - target))

        rows.append({
            "column": col,
            "role": role,
            "predictor_type": "c" if is_classifier else "r",
            "dim": k,
            "target": target,
            "scale": scale,
            "c_est": c,
        })

    info = pd.DataFrame(rows).set_index("column")

    # Common c for supervised predictors
    info["c_used"] = info["c_est"]

    mask = info["role"].eq("supervised")

    if common_c and mask.any():
        classifiers = mask & info["predictor_type"].eq("c")
        reference = classifiers if classifiers.any() else mask
        info.loc[mask, "c_used"] = info.loc[reference, "c_est"].max()

    # gamma / beta = c * K / S
    info["gamma_per_beta"] = (
        info["c_used"]
        * info["dim"]
        / info["scale"]
    )

    ratios = info["gamma_per_beta"].to_numpy()

    # Recommended weights for each beta
    table = pd.DataFrame(
        betas[:, None] * ratios,
        index=pd.Index(betas, name="beta"),
        columns=info.index,
    )

    # Dictionaries compatible with kwargs_loss_fn
    kwargs = {
        float(beta): {
            "recon_loss_weight": 1.0,
            "kl_divergence_weight": float(beta),
            "predictor_loss_weight": (
                beta * ratios[:-1]
            ).tolist(),
            "batch_loss_weight": float(
                beta * ratios[-1]
            ),
        }
        for beta in betas
    }

    return table, kwargs, info
