"""Tests for the sufficient-statistics (streaming) ridge regression primitives."""

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from orc.utils.regressions import (
    RidgeStats,
    init_ridge_stats,
    ridge_regression,
    solve_ridge_stats,
    update_ridge_stats,
)


@pytest.fixture
def parallel_data():
    seq_len, chunks, feat_dim, out_dim = 300, 5, 20, 3
    k1, k2 = jax.random.split(jax.random.key(0))
    feats = jax.random.normal(k1, (seq_len, chunks, feat_dim), dtype=jnp.float64)
    targets = jax.random.normal(k2, (seq_len, chunks, out_dim), dtype=jnp.float64)
    return feats, targets


def test_init_shapes():
    stats = init_ridge_stats(chunks=4, feat_dim=10, out_dim=2, dtype=jnp.float32)
    assert stats.rtr.shape == (4, 10, 10)
    assert stats.rty.shape == (4, 10, 2)
    assert stats.rtr.dtype == jnp.float32
    assert jnp.all(stats.rtr == 0) and jnp.all(stats.rty == 0)


def test_update_matches_gram(parallel_data):
    feats, targets = parallel_data
    stats = update_ridge_stats(init_ridge_stats(5, 20, 3), feats, targets)
    rtr = jnp.einsum("tcf,tcg->cfg", feats, feats)
    rty = jnp.einsum("tcf,tco->cfo", feats, targets)
    assert jnp.allclose(stats.rtr, rtr, rtol=1e-12)
    assert jnp.allclose(stats.rty, rty, rtol=1e-12)


@pytest.mark.parametrize("block", [1, 7, 100, 300])
def test_update_is_additive(parallel_data, block):
    feats, targets = parallel_data
    one = update_ridge_stats(init_ridge_stats(5, 20, 3), feats, targets)
    many = init_ridge_stats(5, 20, 3)
    for i in range(0, feats.shape[0], block):
        many = update_ridge_stats(many, feats[i : i + block], targets[i : i + block])
    assert jnp.allclose(one.rtr, many.rtr, rtol=1e-10)
    assert jnp.allclose(one.rty, many.rty, rtol=1e-10)


def test_stats_add(parallel_data):
    feats, targets = parallel_data
    zero = init_ridge_stats(5, 20, 3)
    a = update_ridge_stats(zero, feats[:100], targets[:100])
    b = update_ridge_stats(zero, feats[100:], targets[100:])
    both = update_ridge_stats(zero, feats, targets)
    assert isinstance(a + b, RidgeStats)
    assert jnp.allclose((a + b).rtr, both.rtr, rtol=1e-10)


def test_update_leading_traj_axis(parallel_data):
    feats, targets = parallel_data
    zero = init_ridge_stats(5, 20, 3)
    flat = update_ridge_stats(zero, feats, targets)
    batched = update_ridge_stats(
        zero, feats.reshape(3, 100, 5, 20), targets.reshape(3, 100, 5, 3)
    )
    assert jnp.allclose(flat.rtr, batched.rtr, rtol=1e-10)
    assert jnp.allclose(flat.rty, batched.rty, rtol=1e-10)


def test_update_shape_mismatch(parallel_data):
    feats, targets = parallel_data
    with pytest.raises(ValueError):
        update_ridge_stats(init_ridge_stats(5, 20, 3), feats, targets[:-1])


def test_solve_matches_parallel_ridge(parallel_data):
    feats, targets = parallel_data
    beta = 1e-4
    stats = update_ridge_stats(init_ridge_stats(5, 20, 3), feats, targets)
    cmat = solve_ridge_stats(stats, beta)
    ref = jnp.stack(
        [ridge_regression(feats[:, c], targets[:, c], beta) for c in range(5)]
    )
    assert cmat.shape == (5, 3, 20)
    assert jnp.allclose(cmat, ref, rtol=1e-8, atol=1e-10)


def test_solve_matches_single_ridge(parallel_data):
    feats, targets = parallel_data
    beta = 1e-4
    stats = update_ridge_stats(init_ridge_stats(1, 20, 3), feats[:, :1], targets[:, :1])
    cmat = solve_ridge_stats(stats, beta)[0]
    ref = ridge_regression(feats[:, 0], targets[:, 0], beta)
    assert jnp.allclose(cmat, ref, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 5, 10])
def test_solve_batch_size_independent(parallel_data, batch_size):
    feats, targets = parallel_data
    stats = update_ridge_stats(init_ridge_stats(5, 20, 3), feats, targets)
    full = solve_ridge_stats(stats, 1e-4)
    batched = solve_ridge_stats(stats, 1e-4, batch_size=batch_size)
    assert jnp.allclose(full, batched, rtol=1e-12)


def test_float32(parallel_data):
    feats, targets = parallel_data
    feats, targets = feats.astype(jnp.float32), targets.astype(jnp.float32)
    stats = update_ridge_stats(
        init_ridge_stats(5, 20, 3, dtype=jnp.float32), feats, targets
    )
    cmat = solve_ridge_stats(stats, 1e-3)
    assert cmat.dtype == jnp.float32
    ref = jnp.stack(
        [ridge_regression(feats[:, c], targets[:, c], 1e-3) for c in range(5)]
    )
    assert jnp.allclose(cmat, ref, rtol=1e-3, atol=1e-4)


def test_update_casts_to_accumulator_dtype(parallel_data):
    feats, targets = parallel_data
    stats = update_ridge_stats(
        init_ridge_stats(5, 20, 3, dtype=jnp.float64),
        feats.astype(jnp.float32),
        targets.astype(jnp.float32),
    )
    assert stats.rtr.dtype == jnp.float64


def test_jit_and_grad(parallel_data):
    feats, targets = parallel_data

    @jax.jit
    def loss(scale):
        stats = update_ridge_stats(init_ridge_stats(5, 20, 3), scale * feats, targets)
        return jnp.sum(solve_ridge_stats(stats, 1e-4) ** 2)

    g = jax.grad(loss)(1.0)
    assert jnp.isfinite(g)
