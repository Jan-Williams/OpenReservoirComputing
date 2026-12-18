"""Implements common regressions used to train RC models."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array


def ridge_regression(res_seq: Array, target_seq: Array, beta: float = 1e-7):
    """Solve a single matrix ridge regression problem.

    Parameters
    ----------
    res_seq : Array
        Sequence of training reservoir states, (shape=(seq_len, res_dim)).
    target_seq : Array
        Sequence of training targe states, (shape=(seq_len, out_dim)).
    beta : float
        Tikhonov regularization parameter.

    Returns
    -------
    Array
        Solution to ridge regression s.t. cmat @ res_seq = target_seq.
    """
    dtype = jnp.result_type(res_seq, target_seq)
    stats = init_ridge_stats(1, res_seq.shape[-1], target_seq.shape[-1], dtype)
    stats = update_ridge_stats(stats, res_seq[:, None, :], target_seq[:, None, :])
    return solve_ridge_stats(stats, beta)[0]


############### RIDGE REGRESSION VIA SUFFICIENT STATISTICS (RᵀR, RᵀY) ###############


class RidgeStats(eqx.Module):
    """Sufficient statistics for a (parallel) ridge regression.

    Ridge regression only needs the Gram matrices ``RᵀR`` and ``RᵀY`` of the
    features ``R`` and targets ``Y``. Both are sums over samples, so they can be
    accumulated block by block (over time, trajectories or devices) without ever
    holding all of ``R`` in memory.

    Attributes
    ----------
    rtr : Array
        Accumulated ``RᵀR`` per chunk, (shape=(chunks, feat_dim, feat_dim)).
    rty : Array
        Accumulated ``RᵀY`` per chunk, (shape=(chunks, feat_dim, out_dim)).
    """

    rtr: Array
    rty: Array

    def __add__(self, other: "RidgeStats") -> "RidgeStats":
        """Combine statistics accumulated on disjoint sets of samples."""
        return RidgeStats(self.rtr + other.rtr, self.rty + other.rty)


def init_ridge_stats(
    chunks: int, feat_dim: int, out_dim: int, dtype: DTypeLike = jnp.float64
) -> RidgeStats:
    """Create zero-initialized ridge regression statistics.

    Parameters
    ----------
    chunks : int
        Number of independent regressions (parallel reservoirs). Use 1 for a
        single regression.
    feat_dim : int
        Dimension of the features (e.g. reservoir dimension).
    out_dim : int
        Dimension of the targets, per chunk.
    dtype : DTypeLike
        Data type of the accumulators.

    Returns
    -------
    RidgeStats
        Zero statistics.
    """
    return RidgeStats(
        rtr=jnp.zeros((chunks, feat_dim, feat_dim), dtype=dtype),
        rty=jnp.zeros((chunks, feat_dim, out_dim), dtype=dtype),
    )


def update_ridge_stats(stats: RidgeStats, feats: Array, targets: Array) -> RidgeStats:
    """Add a block of samples to ridge regression statistics.

    Parameters
    ----------
    stats : RidgeStats
        Statistics accumulated so far.
    feats : Array
        Features, (shape=(..., chunks, feat_dim)). All leading axes (time,
        trajectories, ...) are summed over.
    targets : Array
        Targets, (shape=(..., chunks, out_dim)), with the same leading axes as
        ``feats``.

    Returns
    -------
    RidgeStats
        Updated statistics.
    """
    if feats.shape[:-1] != targets.shape[:-1]:
        raise ValueError(
            "feats and targets must agree on all axes but the last, got "
            f"{feats.shape} and {targets.shape}."
        )
    hi = jax.lax.Precision.HIGHEST  # no TF32/bf16 shortcuts on accelerators
    dtype = stats.rtr.dtype
    feats = feats.astype(dtype)
    targets = targets.astype(dtype)
    rtr = jnp.einsum("...cf,...cg->cfg", feats, feats, precision=hi)
    rty = jnp.einsum("...cf,...co->cfo", feats, targets, precision=hi)
    return RidgeStats(stats.rtr + rtr, stats.rty + rty)


def solve_ridge_stats(
    stats: RidgeStats, beta: float, batch_size: int | None = None
) -> Array:
    """Solve the ridge regression described by accumulated statistics.

    Solves ``(RᵀR + βI) Cᵀ = RᵀY`` for every chunk with a Cholesky factorization
    (``RᵀR + βI`` is symmetric positive definite for ``beta > 0``).

    Parameters
    ----------
    stats : RidgeStats
        Accumulated statistics.
    beta : float
        Tikhonov regularization parameter. Must be positive unless ``RᵀR`` is
        itself positive definite.
    batch_size : int, optional
        Number of chunks solved at once. If None (default), all chunks are
        solved together; smaller values reduce peak memory.

    Returns
    -------
    Array
        Readout matrices, (shape=(chunks, out_dim, feat_dim)), s.t.
        ``cmat[c] @ r ≈ y`` for chunk ``c``.
    """
    eye = jnp.eye(stats.rtr.shape[-1], dtype=stats.rtr.dtype)

    def one(mats):
        rtr, rty = mats
        # assume_a="pos" selects Cholesky and reuses the factorization for gradients.
        return jax.scipy.linalg.solve(rtr + beta * eye, rty, assume_a="pos").T

    return jax.lax.map(one, (stats.rtr, stats.rty), batch_size=batch_size)


def fit_readout_from_stats(
    model: eqx.Module,
    stats: RidgeStats,
    beta: float = 8e-8,
    batch_size: int | None = None,
):
    """Set a model's readout weights from accumulated ridge statistics.

    Works with any model that has a ``readout`` attribute implementing
    ``set_wout`` (forecasters, controllers and classifiers).

    Parameters
    ----------
    model : eqx.Module
        Model whose readout is to be fit.
    stats : RidgeStats
        Statistics accumulated with, e.g., ``accumulate_RCForecaster``.
    beta : float
        Tikhonov regularization parameter.
    batch_size : int, optional
        Number of chunks solved at once, see ``solve_ridge_stats``.

    Returns
    -------
    eqx.Module
        Model with updated readout weights.
    """
    cmat = solve_ridge_stats(stats, beta, batch_size)
    if model.readout.chunks == 0:  # ty: ignore[unresolved-attribute]
        cmat = cmat[0]
    new_readout = model.readout.set_wout(cmat)  # ty: ignore[unresolved-attribute]
    return eqx.tree_at(lambda m: m.readout, model, new_readout)


def fit_readout(
    model: eqx.Module,
    feats: Array,
    targets: Array,
    beta: float = 8e-8,
    batch_size: int | None = None,
):
    """Fit a model's readout by ridge regression on prepared features.

    Parameters
    ----------
    model : eqx.Module
        Model with a ``readout`` attribute implementing ``set_wout``.
    feats : Array
        Features from ``readout.prepare_train``, (shape=(n_samples, chunks,
        feat_dim)), or (shape=(n_samples, feat_dim)) when ``readout.chunks == 0``.
    targets : Array
        Targets from ``readout.prepare_target``, with the same leading axes.
    beta : float
        Tikhonov regularization parameter.
    batch_size : int, optional
        Number of chunks solved at once, see ``solve_ridge_stats``.

    Returns
    -------
    eqx.Module
        Model with updated readout weights.
    """
    if model.readout.chunks == 0:  # ty: ignore[unresolved-attribute]
        feats, targets = feats[..., None, :], targets[..., None, :]
    stats = init_ridge_stats(
        chunks=feats.shape[-2],
        feat_dim=feats.shape[-1],
        out_dim=targets.shape[-1],
        dtype=jnp.result_type(feats, targets),
    )
    stats = update_ridge_stats(stats, feats, targets)
    return fit_readout_from_stats(model, stats, beta, batch_size)
