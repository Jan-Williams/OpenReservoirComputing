"""Block-wise teacher forcing that accumulates ridge statistics.

Shared by the streaming trainers of forecasters and controllers. Reservoir states
are produced one block of ``block_size`` steps at a time, folded into ``RᵀR`` and
``RᵀY`` and discarded, so peak memory scales with ``block_size`` rather than with
the length of the training data.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from orc.readouts import ReadoutBase
from orc.utils.regressions import RidgeStats, init_ridge_stats, update_ridge_stats


def _check_block_args(spinup: int, block_size: int) -> None:
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be a positive integer, got {block_size}.")
    if not isinstance(spinup, int) or spinup < 0:
        raise ValueError(f"spinup must be a non-negative integer, got {spinup}.")


@eqx.filter_jit
def _stream_ridge_stats(
    force: Callable,
    readout: ReadoutBase,
    inputs: tuple[Array, ...],
    targets: Array,
    state: Array,
    stats: RidgeStats | None,
    spinup: int,
    block_size: int,
    multi_sequence: bool,
) -> tuple[RidgeStats, Array]:
    """Teacher force in blocks and accumulate ridge regression statistics.

    The training pairs are (state after consuming ``inputs[i]``, ``targets[i]``)
    for ``i >= spinup``.

    Parameters
    ----------
    force : Callable
        ``force(*input_blocks, state) -> states``, e.g. a model's bound ``force``
        method. ``states[-1]`` must be the state from which forcing continues.
    readout : ReadoutBase
        Readout whose ``prepare_train``/``prepare_target`` map states and targets
        to regression features. Both must act on each time step independently.
    inputs : tuple of Array
        Time-major input sequences, each (shape=(seq_len, ...)), or
        (shape=(n_traj, seq_len, ...)) when ``multi_sequence``.
    targets : Array
        Targets aligned with ``inputs``.
    state : Array
        Initial reservoir state (with a leading trajectory axis when
        ``multi_sequence``).
    stats : RidgeStats or None
        Statistics to add to. If None, zero statistics of the right shape are
        created.
    spinup : int
        Number of leading pairs that only advance the reservoir.
    block_size : int
        Number of time steps forced per block.
    multi_sequence : bool
        Whether there is a leading trajectory axis.

    Returns
    -------
    stats : RidgeStats
        Updated statistics.
    state : Array
        Reservoir state after consuming all of ``inputs``.
    """
    t_axis = 1 if multi_sequence else 0
    seq_len = targets.shape[t_axis]
    for x in inputs:
        if x.shape[t_axis] != seq_len:
            raise ValueError("All input sequences must match the targets in length.")

    if multi_sequence:
        force_fn = eqx.filter_vmap(force)
        prep_train = eqx.filter_vmap(readout.prepare_train)
        prep_target = eqx.filter_vmap(readout.prepare_target)
    else:
        force_fn, prep_train, prep_target = (
            force,
            readout.prepare_train,
            readout.prepare_target,
        )

    def last(states):
        return states[:, -1] if multi_sequence else states[-1]

    def features(states, tgt):
        feats, tgts = prep_train(states), prep_target(tgt)
        if readout.chunks == 0:  # add a chunk axis of 1
            feats, tgts = feats[..., None, :], tgts[..., None, :]
        return feats, tgts

    def window(tree, start, length):
        return jax.tree.map(
            lambda a: jax.lax.dynamic_slice_in_dim(a, start, length, axis=t_axis),
            tree,
        )

    if stats is None:

        def one_step():
            return features(
                force_fn(*window(inputs, 0, 1), state), window(targets, 0, 1)
            )

        f_shape, t_shape = jax.eval_shape(one_step)
        stats = init_ridge_stats(
            chunks=f_shape.shape[-2],
            feat_dim=f_shape.shape[-1],
            out_dim=t_shape.shape[-1],
            dtype=f_shape.dtype,
        )

    spinup = min(spinup, seq_len)
    if spinup > 0:
        state = last(force_fn(*window(inputs, 0, spinup), state))

    def add_block(carry, start, length):
        stats, state = carry
        states = force_fn(*window(inputs, start, length), state)
        feats, tgts = features(states, window(targets, start, length))
        return update_ridge_stats(stats, feats, tgts), last(states)

    n_full, rem = divmod(seq_len - spinup, block_size)
    carry = (stats, state)
    if n_full > 0:

        def scan_fn(carry, i):
            return add_block(carry, spinup + i * block_size, block_size), None

        carry, _ = jax.lax.scan(scan_fn, carry, jnp.arange(n_full))
    if rem > 0:  # ragged tail: one more block of static length rem, no padding
        carry = add_block(carry, spinup + n_full * block_size, rem)
    return carry
