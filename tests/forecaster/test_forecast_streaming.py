"""Tests for streaming (block-wise) training of forecasters.

Every streaming fit is compared against ``train_RCForecaster``, which stores the
full reservoir trajectory. A moderate ``beta`` keeps the normal equations well
conditioned enough that the two solvers (Cholesky vs. ``solve``) and summation
orders agree to tight tolerances.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from helpers import assert_same_fit, forced_states

import orc
import orc.data
from orc.utils.regressions import fit_readout_from_stats

BETA = 1e-4
SEQ_LEN = 300


def assert_equivalent(
    model, train_seq, *, multi_sequence=False, block_size=1000, **kwargs
):
    """Streaming and materialized training give the same readout and state."""
    ref, R = orc.forecaster.train_RCForecaster(
        model, train_seq, beta=BETA, multi_sequence=multi_sequence, **kwargs
    )
    out, final = orc.forecaster.train_RCForecaster_streaming(
        model,
        train_seq,
        beta=BETA,
        multi_sequence=multi_sequence,
        block_size=block_size,
        **kwargs,
    )
    assert out.readout.wout.shape == ref.readout.wout.shape
    spinup = kwargs.get("spinup", 0)
    assert_same_fit(out, ref, R[:, spinup:] if multi_sequence else R[spinup:])
    expected_final = R[:, -1] if multi_sequence else R[-1]
    assert final.shape == expected_final.shape
    assert jnp.allclose(final, expected_final, rtol=1e-12, atol=1e-12)
    return out, final


@pytest.fixture
def lorenz():
    U, _ = orc.data.lorenz63(tN=5, dt=0.01, u0=np.array([0.05, 1.0, 1.05]))
    return U[:SEQ_LEN]


@pytest.fixture
def lorenz_segments():
    u0s = [
        np.array([0.05, 1.0, 1.05]),
        np.array([1.0, 0.5, 2.0]),
        np.array([-1.0, 2.0, 0.5]),
    ]
    return jnp.stack(
        [orc.data.lorenz63(tN=5, dt=0.01, u0=u0)[0][:SEQ_LEN] for u0 in u0s]
    )


@pytest.fixture
def sines():
    Nx, T = 32, 300
    freqs = jnp.linspace(0.5, 5.0, Nx)
    t = jnp.arange(T).reshape(-1, 1)
    return jnp.sin(2 * jnp.pi * freqs * t / T)


@pytest.fixture
def esn():
    return orc.forecaster.ESNForecaster(data_dim=3, res_dim=150, seed=0)


##################### BLOCKING LOGIC #####################


@pytest.mark.parametrize("block_size", [1, 7, SEQ_LEN, SEQ_LEN + 50])
@pytest.mark.parametrize("spinup", [0, 20])
def test_block_sizes_and_spinup(esn, lorenz, block_size, spinup):
    assert_equivalent(esn, lorenz, spinup=spinup, block_size=block_size)


@pytest.mark.parametrize("block_size", [7, 64])
def test_explicit_target(esn, lorenz, block_size):
    train, target = lorenz[:250], lorenz[1:251]
    assert_equivalent(esn, train, target_seq=target, spinup=10, block_size=block_size)


def test_initial_res_state(esn, lorenz):
    r0 = jax.random.normal(jax.random.key(1), esn.driver.default_state().shape)
    assert_equivalent(esn, lorenz, initial_res_state=r0, block_size=16)


def test_batch_size(lorenz, sines):
    model = orc.forecaster.ESNForecaster(
        data_dim=32, res_dim=100, seed=0, chunks=8, locality=2
    )
    out_full, _ = orc.forecaster.train_RCForecaster_streaming(
        model, sines, beta=BETA, block_size=50
    )
    out_batched, _ = orc.forecaster.train_RCForecaster_streaming(
        model, sines, beta=BETA, block_size=50, batch_size=3
    )
    assert_same_fit(out_full, out_batched, forced_states(model, sines))


##################### MODEL / READOUT COVERAGE #####################


def test_quadratic_readout(lorenz):
    model = orc.forecaster.ESNForecaster(
        data_dim=3, res_dim=150, seed=0, quadratic=True
    )
    assert_equivalent(model, lorenz, spinup=10, block_size=33)


@pytest.mark.parametrize("periodic", [True, False])
def test_parallel_esn(sines, periodic):
    model = orc.forecaster.ESNForecaster(
        data_dim=32, res_dim=100, seed=0, chunks=8, locality=2, periodic=periodic
    )
    assert_equivalent(model, sines, spinup=10, block_size=40)


def test_ensemble_esn(lorenz):
    model = orc.forecaster.EnsembleESNForecaster(
        data_dim=3, res_dim=100, chunks=4, seed=0
    )
    assert_equivalent(model, lorenz, spinup=10, block_size=40)


def test_custom_chunks0_readout(lorenz):
    class SimpleReadout(orc.readouts.ReadoutBase):
        wout: jnp.ndarray

        def __init__(self, out_dim, res_dim):
            super().__init__(out_dim, res_dim)
            self.wout = jnp.zeros((out_dim, res_dim))

        def readout(self, res_state):
            return self.wout @ res_state

    class SimpleForecaster(orc.forecaster.RCForecasterBase):
        pass

    model = SimpleForecaster(
        orc.drivers.ESNDriver(res_dim=150, seed=0),
        SimpleReadout(out_dim=3, res_dim=150),
        orc.embeddings.LinearEmbedding(in_dim=3, res_dim=150, scaling=1.0, seed=0),
    )
    assert model.readout.chunks == 0
    out, _ = assert_equivalent(model, lorenz, spinup=10, block_size=40)
    assert out.readout.wout.shape == (3, 150)


def test_custom_gru_forecaster(lorenz):
    class GRUForecaster(orc.forecaster.RCForecasterBase):
        pass

    model = GRUForecaster(
        orc.drivers.GRUDriver(res_dim=100, input_rescaling=5.0, seed=0),
        orc.readouts.LinearReadout(out_dim=3, res_dim=100, seed=0),
        orc.embeddings.LinearEmbedding(in_dim=3, res_dim=100, scaling=0.1, seed=0),
    )
    assert_equivalent(model, lorenz, spinup=10, block_size=40)


def test_cesn_not_supported(lorenz):
    model = orc.forecaster.CESNForecaster(data_dim=3, res_dim=50, seed=0)
    with pytest.raises(NotImplementedError):
        orc.forecaster.train_RCForecaster_streaming(model, lorenz)
    with pytest.raises(NotImplementedError):
        orc.forecaster.accumulate_RCForecaster(model, lorenz[:-1], lorenz[1:])


def test_streaming_forecast_skill():
    """A streaming-trained ESN forecasts Lorenz as well as the reference test."""
    U, _ = orc.data.lorenz63(tN=100, dt=0.01, u0=np.array([0.05, 1, 1.05]))
    split = int(0.8 * U.shape[0])
    U_train, U_test = U[:split], U[split:]
    esn = orc.forecaster.ESNForecaster(data_dim=3, res_dim=1000, seed=0, quadratic=True)
    esn, r = orc.forecaster.train_RCForecaster_streaming(esn, U_train, block_size=500)
    U_pred = esn.forecast(fcast_len=100, res_state=r)
    assert (jnp.linalg.norm(U_pred - U_test[:100]) / 100) < 1e-3


##################### MULTI-SEQUENCE #####################


def test_multi_seq_n1_matches_single(esn, lorenz):
    single, r_single = orc.forecaster.train_RCForecaster_streaming(
        esn, lorenz, spinup=20, beta=BETA, block_size=32
    )
    multi, r_multi = orc.forecaster.train_RCForecaster_streaming(
        esn, lorenz[None], spinup=20, beta=BETA, block_size=32, multi_sequence=True
    )
    assert_same_fit(single, multi, forced_states(esn, lorenz)[20:])
    assert jnp.allclose(r_single, r_multi[0])


@pytest.mark.parametrize("block_size", [1, 32, SEQ_LEN])
def test_multi_seq(esn, lorenz_segments, block_size):
    assert_equivalent(
        esn, lorenz_segments, spinup=20, block_size=block_size, multi_sequence=True
    )


def test_multi_seq_explicit_target(esn, lorenz_segments):
    train, target = lorenz_segments[:, :250], lorenz_segments[:, 1:251]
    assert_equivalent(
        esn, train, target_seq=target, spinup=10, block_size=32, multi_sequence=True
    )


##################### OUT-OF-CORE PATTERN #####################


@pytest.mark.parametrize("splits", [[100, 200], [1, 50, 299], [150]])
def test_accumulate_host_splits(esn, lorenz, splits):
    """Accumulating over host-side segments equals a single streaming fit."""
    x, y = lorenz[:-1], lorenz[1:]
    spinup = 20
    ref, _ = orc.forecaster.train_RCForecaster_streaming(
        esn, lorenz, spinup=spinup, beta=BETA, block_size=16
    )

    stats, state = None, None
    bounds = [0, *splits, x.shape[0]]
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        stats, state = orc.forecaster.accumulate_RCForecaster(
            esn,
            np.asarray(x[a:b]),  # host arrays, as from a memmap
            np.asarray(y[a:b]),
            stats=stats,
            res_state=state,
            spinup=max(0, min(spinup - a, b - a)),  # spinup may span segments
            block_size=16,
        )
    model = fit_readout_from_stats(esn, stats, beta=BETA)
    assert_same_fit(model, ref, forced_states(esn, lorenz)[spinup:])

    # state after x[-1] advanced on y[-1] is the forecasting state
    _, R = orc.forecaster.train_RCForecaster(esn, lorenz, beta=BETA)
    assert jnp.allclose(state, R[-2])


def test_accumulate_shape_mismatch(esn, lorenz):
    with pytest.raises(ValueError):
        orc.forecaster.accumulate_RCForecaster(esn, lorenz, lorenz[1:])


##################### VALIDATION #####################


def test_spinup_validation(esn, lorenz):
    with pytest.raises(ValueError):
        orc.forecaster.train_RCForecaster_streaming(esn, lorenz, spinup=SEQ_LEN)
    with pytest.raises(ValueError):
        orc.forecaster.train_RCForecaster_streaming(esn, lorenz, spinup=-1)


@pytest.mark.parametrize("block_size", [0, -3, 2.5])
def test_block_size_validation(esn, lorenz, block_size):
    with pytest.raises(ValueError):
        orc.forecaster.train_RCForecaster_streaming(esn, lorenz, block_size=block_size)


##################### JAX TRANSFORMS #####################


def test_jax_jit(esn, lorenz):
    train = jax.jit(
        orc.forecaster.train_RCForecaster_streaming,
        static_argnames=("spinup", "block_size", "multi_sequence"),
    )
    out_jit, r_jit = train(esn, lorenz, spinup=10, beta=BETA, block_size=32)
    out, r = orc.forecaster.train_RCForecaster_streaming(
        esn, lorenz, spinup=10, beta=BETA, block_size=32
    )
    assert_same_fit(out_jit, out, forced_states(esn, lorenz)[10:])
    assert jnp.allclose(r_jit, r)


def test_filter_jit_multi_seq(esn, lorenz_segments):
    @eqx.filter_jit
    def train(model, seq):
        return orc.forecaster.train_RCForecaster_streaming(
            model, seq, spinup=10, beta=BETA, block_size=32, multi_sequence=True
        )

    out_jit, _ = train(esn, lorenz_segments)
    out, _ = orc.forecaster.train_RCForecaster_streaming(
        esn, lorenz_segments, spinup=10, beta=BETA, block_size=32, multi_sequence=True
    )
    states = forced_states(esn, lorenz_segments, multi_sequence=True)[:, 10:]
    assert_same_fit(out_jit, out, states)


def test_grad_through_streaming_fit(lorenz):
    """Gradients w.r.t. the embedding flow through the streaming fit."""
    esn = orc.forecaster.ESNForecaster(data_dim=3, res_dim=50, seed=0)
    U = lorenz[:120]

    def loss(model):
        model, r = orc.forecaster.train_RCForecaster_streaming(
            model, U[:100], beta=BETA, block_size=25
        )
        return jnp.mean((model.forecast(20, r) - U[100:]) ** 2)

    grads = eqx.filter_grad(loss)(esn)
    leaves = jax.tree.leaves(eqx.filter(grads.embedding, eqx.is_array))
    assert leaves and all(jnp.all(jnp.isfinite(g)) for g in leaves)
