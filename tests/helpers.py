"""Shared assertions for tests that compare trained models.

Compare what a readout predicts, not its weights. ``RᵀR + βI`` is often badly
conditioned (condition numbers around 1e13 are common), so two mathematically
equivalent computations, such as jit versus eager or streaming versus standard,
can give readout weights that differ well beyond round-off. Those differences lie
in directions the training states barely explore, so predictions on the training
states still agree closely. See examples/streaming.ipynb.
"""

import equinox as eqx
import jax.numpy as jnp

# Relative to the largest prediction. Measured differences between equivalent
# computations are around 1e-8 relative, even when weights differ by 1e-2.
PRED_RTOL = 1e-6


def forced_states(model, *seqs, multi_sequence=False):
    """Reservoir states from forcing ``model`` from its driver's default state.

    ``seqs`` are the sequences ``model.force`` takes before the state, e.g.
    ``(train_seq,)`` for forecasters or ``(train_seq, control_seq)`` for
    controllers. With ``multi_sequence``, each has a leading trajectory axis.
    """
    state = model.driver.default_state()

    def force(*s):
        return model.force(*s, state)

    return eqx.filter_vmap(force)(*seqs) if multi_sequence else force(*seqs)


def readout_predictions(model, states):
    """Apply ``model.readout`` to every state, flattening any leading axes."""
    state_shape = model.driver.default_state().shape
    flat = states.reshape((-1, *state_shape))
    return eqx.filter_vmap(model.readout.readout)(flat)


def assert_same_predictions(pred_a, pred_b, rtol=PRED_RTOL):
    """Predictions agree to ``rtol`` times the largest prediction magnitude."""
    assert pred_a.shape == pred_b.shape
    scale = max(1.0, float(jnp.max(jnp.abs(pred_b))))
    err = float(jnp.max(jnp.abs(pred_a - pred_b)))
    assert err <= rtol * scale, (
        f"max prediction difference {err:.2e} exceeds {rtol * scale:.2e}"
    )


def assert_same_fit(model_a, model_b, states, rtol=PRED_RTOL):
    """Two trained models make the same readout predictions on ``states``.

    Pass the training states after spinup: the regression only constrains the
    readout in the directions those states explore.
    """
    assert model_a.readout.wout.shape == model_b.readout.wout.shape
    assert_same_predictions(
        readout_predictions(model_a, states),
        readout_predictions(model_b, states),
        rtol,
    )


def with_readout_weights(model, wout):
    """Copy of ``model`` whose readout has weights ``wout``."""
    return eqx.tree_at(lambda m: m.readout, model, model.readout.set_wout(wout))
