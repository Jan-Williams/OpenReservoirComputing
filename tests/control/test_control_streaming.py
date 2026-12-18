"""Tests for streaming (block-wise) training of controllers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from helpers import assert_same_fit, forced_states

import orc
import orc.control
import orc.data
from orc.utils.regressions import fit_readout_from_stats

BETA = 1e-4
SEQ_LEN = 200


@pytest.fixture
def segments():
    u0s = [
        np.array([0.05, 1.0, 1.05]),
        np.array([1.0, 0.5, 2.0]),
        np.array([-1.0, 2.0, 0.5]),
    ]
    states = jnp.stack(
        [orc.data.lorenz63(tN=5, dt=0.01, u0=u0)[0][:SEQ_LEN] for u0 in u0s]
    )
    time = jnp.arange(SEQ_LEN, dtype=jnp.float64).reshape(-1, 1)
    controls = jnp.stack(
        [
            0.1 * jnp.sin(2 * jnp.pi * (i + 1) * time / SEQ_LEN * jnp.array([1.0, 1.5]))
            for i in range(3)
        ]
    )
    return states, controls


@pytest.fixture
def controller():
    return orc.control.ESNController(data_dim=3, control_dim=2, res_dim=120, seed=0)


def assert_equivalent(
    model, train_seq, control_seq, multi_sequence=False, block_size=1000, **kwargs
):
    ref, R = orc.control.train_RCController(
        model,
        train_seq,
        control_seq,
        beta=BETA,
        multi_sequence=multi_sequence,
        **kwargs,
    )
    out, final = orc.control.train_RCController_streaming(
        model,
        train_seq,
        control_seq,
        beta=BETA,
        multi_sequence=multi_sequence,
        block_size=block_size,
        **kwargs,
    )
    spinup = kwargs.get("spinup", 0)
    assert_same_fit(out, ref, R[:, spinup:] if multi_sequence else R[spinup:])
    expected = R[:, -1] if multi_sequence else R[-1]
    assert jnp.allclose(final, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("block_size", [1, 7, SEQ_LEN])
@pytest.mark.parametrize("spinup", [0, 15])
def test_single_sequence(controller, segments, block_size, spinup):
    states, controls = segments
    assert_equivalent(
        controller, states[0], controls[0], spinup=spinup, block_size=block_size
    )


def test_explicit_target(controller, segments):
    states, controls = segments
    assert_equivalent(
        controller,
        states[0, :150],
        controls[0, :150],
        target_seq=states[0, 1:151],
        spinup=10,
        block_size=32,
    )


def test_quadratic(segments):
    states, controls = segments
    model = orc.control.ESNController(
        data_dim=3, control_dim=2, res_dim=120, seed=0, quadratic=True
    )
    assert_equivalent(model, states[0], controls[0], spinup=10, block_size=32)


@pytest.mark.parametrize("block_size", [1, 32])
def test_multi_sequence(controller, segments, block_size):
    states, controls = segments
    assert_equivalent(
        controller,
        states,
        controls,
        multi_sequence=True,
        spinup=10,
        block_size=block_size,
    )


def test_accumulate_host_splits(controller, segments):
    states, controls = segments
    x, c, y = states[0, :-1], controls[0, :-1], states[0, 1:]
    ref, _ = orc.control.train_RCController_streaming(
        controller, states[0], controls[0], spinup=10, beta=BETA, block_size=16
    )
    stats, state = None, None
    for a, b in [(0, 70), (70, 199)]:
        stats, state = orc.control.accumulate_RCController(
            controller,
            np.asarray(x[a:b]),
            np.asarray(c[a:b]),
            np.asarray(y[a:b]),
            stats=stats,
            res_state=state,
            spinup=10 if a == 0 else 0,
            block_size=16,
        )
    model = fit_readout_from_stats(controller, stats, beta=BETA)
    assert_same_fit(model, ref, forced_states(controller, states[0], controls[0])[10:])


def test_validation(controller, segments):
    states, controls = segments
    with pytest.raises(ValueError):
        orc.control.train_RCController_streaming(
            controller, states[0], controls[0, :-1]
        )
    with pytest.raises(ValueError):
        orc.control.train_RCController_streaming(
            controller, states[0], controls[0], spinup=SEQ_LEN
        )
    with pytest.raises(ValueError):
        orc.control.train_RCController_streaming(
            controller, states[0], controls[0], block_size=0
        )
    with pytest.raises(ValueError):
        orc.control.accumulate_RCController(
            controller, states[0, :-1], controls[0, :-2], states[0, 1:]
        )


def test_jax_jit(controller, segments):
    states, controls = segments
    train = jax.jit(
        orc.control.train_RCController_streaming,
        static_argnames=("spinup", "block_size", "multi_sequence"),
    )
    out_jit, r_jit = train(
        controller, states, controls, spinup=10, block_size=32, multi_sequence=True
    )
    out, r = orc.control.train_RCController_streaming(
        controller, states, controls, spinup=10, block_size=32, multi_sequence=True
    )
    forced = forced_states(controller, states, controls, multi_sequence=True)
    assert_same_fit(out_jit, out, forced[:, 10:])
    assert jnp.allclose(r_jit, r)
