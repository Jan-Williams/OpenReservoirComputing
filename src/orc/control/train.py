"""Training functions for reservoir computer controllers."""

from typing import TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from orc.control.base import RCControllerBase
from orc.control.models import ESNController
from orc.utils.regressions import (
    RidgeStats,
    _solve_all_ridge_reg,
    _solve_all_ridge_reg_batched,
    fit_readout_from_stats,
    ridge_regression,
)
from orc.utils.streaming import _check_block_args, _stream_ridge_stats

VariableRCController = TypeVar(name="VariableRCController", bound=RCControllerBase)


def _check_lengths(
    train_seq: Array, control_seq: Array, spinup: int, multi_sequence: bool
) -> None:
    if multi_sequence:
        if train_seq.shape[:2] != control_seq.shape[:2]:
            raise ValueError(
                "train_seq and control_seq must have the same (n_traj, seq_len)."
            )
    else:
        if train_seq.shape[0] != control_seq.shape[0]:
            raise ValueError("train_seq and control_seq must have the same length.")

    seq_len = train_seq.shape[1] if multi_sequence else train_seq.shape[0]
    if spinup >= seq_len:
        raise ValueError(
            "spinup must be less than the length of the training sequence."
        )


def _default_initial_state(model, train_seq: Array, multi_sequence: bool) -> Array:
    """Driver default state, tiled over trajectories when multi_sequence."""
    default = model.driver.default_state()
    if multi_sequence:
        n_traj = train_seq.shape[0]
        return jnp.broadcast_to(default[None], (n_traj,) + default.shape)
    return default


def _training_sequences(
    train_seq: Array,
    control_seq: Array,
    target_seq: Array | None,
    multi_sequence: bool,
) -> tuple[Array, Array, Array]:
    """Return (inputs to force, controls to force, targets) for training.

    The state after consuming step ``i`` of the forced sequences is paired with
    ``target_seq[i]``; the forced sequences have one more step than the targets.
    """
    if target_seq is None:
        tot_seq = train_seq
        tot_control_seq = control_seq
        target_seq = train_seq[:, 1:, :] if multi_sequence else train_seq[1:, :]
    elif multi_sequence:
        tot_seq = jnp.concatenate([train_seq, target_seq[:, -1:, :]], axis=1)
        tot_control_seq = jnp.concatenate([control_seq, control_seq[:, -1:, :]], axis=1)
    else:
        tot_seq = jnp.vstack((train_seq, target_seq[-1:]))
        tot_control_seq = jnp.vstack((control_seq, control_seq[-1:]))
    return tot_seq, tot_control_seq, target_seq


def train_RCController(
    model: VariableRCController,
    train_seq: Array,
    control_seq: Array,
    target_seq: Array | None = None,
    spinup: int = 0,
    initial_res_state: Array | None = None,
    beta: float = 8e-8,
    batch_size: int | None = None,
    multi_sequence: bool = False,
    **force_kwargs,
) -> tuple[VariableRCController, Array]:
    """Unified training function for reservoir computer controllers.

    Works with any model inheriting from RCControllerBase, including
    ESNController and custom models with user-defined readout layers.

    Parameters
    ----------
    model : RCControllerBase
        Reservoir computer controller model to train.
    train_seq : Array
        Training input sequence for reservoir. Shape ``(seq_len, data_dim)``
        for a single trajectory, or ``(n_traj, seq_len, data_dim)`` when
        ``multi_sequence=True``. All trajectories must have the same length.
    control_seq : Array
        Control input sequence for reservoir. Shape ``(seq_len, control_dim)``
        for a single trajectory, or ``(n_traj, seq_len, control_dim)`` when
        ``multi_sequence=True``.
    target_seq : Array, optional
        Target sequence for training reservoir. Shape ``(seq_len, data_dim)``
        for a single trajectory, or ``(n_traj, seq_len, data_dim)`` when
        ``multi_sequence=True``. If None, defaults to train_seq[1:] (or
        train_seq[:, 1:] for multi-sequence).
    spinup : int
        Initial transient of reservoir states to discard per trajectory.
    initial_res_state : Array, optional
        Initial reservoir state. If None, uses model.driver.default_state()
        (tiled across trajectories when ``multi_sequence=True``). When
        ``multi_sequence=True`` and not None, must have a leading trajectory
        axis, i.e. shape ``(n_traj, ...)``.
    beta : float
        Tikhonov regularization parameter.
    batch_size : int, optional
        Number of parallel reservoirs to process in each batch for ridge
        regression. If None (default), processes all reservoirs at once.
        Only used when readout.chunks > 0.
    multi_sequence : bool
        If True, treat train_seq, control_seq, and target_seq as batches of
        trajectories with a leading trajectory axis. Reservoir states from all
        trajectories are concatenated (after spinup) before solving the
        regression. This flag is a static boolean suitable for use as
        ``static_argnums`` when wrapping with ``jax.jit``.
    **force_kwargs
        Additional keyword arguments passed to model.force().

    Returns
    -------
    model : RCControllerBase
        Trained model.
    tot_res_seq : Array
        Full reservoir state sequence from teacher forcing. Shape
        ``(seq_len, ...)`` for single-sequence or ``(n_traj, seq_len, ...)``
        for multi-sequence.
    """
    _check_lengths(train_seq, control_seq, spinup, multi_sequence)

    if initial_res_state is None:
        initial_res_state = _default_initial_state(model, train_seq, multi_sequence)

    tot_seq, tot_control_seq, target_seq = _training_sequences(
        train_seq, control_seq, target_seq, multi_sequence
    )

    if multi_sequence:
        tot_res_seq = eqx.filter_vmap(model.force)(
            tot_seq, tot_control_seq, initial_res_state
        )
        res_seq = tot_res_seq[:, :-1]
        res_seq_train = eqx.filter_vmap(model.readout.prepare_train)(res_seq)
        train_target = eqx.filter_vmap(model.readout.prepare_target)(target_seq)
        res_seq_train = res_seq_train[:, spinup:].reshape(
            (-1,) + res_seq_train.shape[2:]
        )
        train_target = train_target[:, spinup:].reshape((-1,) + train_target.shape[2:])
    else:
        tot_res_seq = model.force(
            tot_seq, tot_control_seq, initial_res_state, **force_kwargs
        )
        res_seq = tot_res_seq[:-1]
        res_seq_train = model.readout.prepare_train(res_seq)
        train_target = model.readout.prepare_target(target_seq)
        res_seq_train = res_seq_train[spinup:]
        train_target = train_target[spinup:]

    if model.readout.chunks > 0:
        if batch_size is None:
            cmat = _solve_all_ridge_reg(res_seq_train, train_target, beta)
        else:
            cmat = _solve_all_ridge_reg_batched(
                res_seq_train, train_target, beta, batch_size
            )
    else:
        cmat = ridge_regression(res_seq_train, train_target, beta)

    new_readout = model.readout.set_wout(cmat)
    model = eqx.tree_at(lambda m: m.readout, model, new_readout)

    return model, tot_res_seq


def train_ESNController(
    model: ESNController,
    train_seq: Array,
    control_seq: Array,
    target_seq: Array | None = None,
    spinup: int = 0,
    initial_res_state: Array | None = None,
    beta: float = 8e-8,
    multi_sequence: bool = False,
) -> tuple[ESNController, Array]:
    """Training function for ESNController.

    Parameters
    ----------
    model : ESNController
        ESNController model to train.
    train_seq : Array
        Training input sequence for reservoir, (shape=(seq_len, data_dim)).
    control_seq : Array
        Control input sequence for reservoir, (shape=(seq_len, control_dim)).
    target_seq : Array
        Target sequence for training reservoir, (shape=(seq_len, data_dim)).
        If None, defaults to train_seq[1:].
    initial_res_state : Array
        Initial reservoir state, (shape=(res_dim,)).
    spinup : int
        Initial transient of reservoir states to discard.
    beta : float
        Tikhonov regularization parameter.
    multi_sequence : bool
        If True, treat train_seq and control_seq as batches of trajectories
        with shape (n_traj, seq_len, ...). See train_RCController for details.

    Returns
    -------
    model : ESNController
        Trained ESN controller model.
    res_seq : Array
        Training sequence of reservoir states.
    """
    if not isinstance(model, ESNController):
        raise TypeError("Model must be an ESNController.")

    return train_RCController(
        model,
        train_seq,
        control_seq,
        target_seq,
        spinup,
        initial_res_state,
        beta,
        multi_sequence=multi_sequence,
    )


######################### STREAMING TRAINING #########################


def accumulate_RCController(
    model: RCControllerBase,
    train_seq: Array,
    control_seq: Array,
    target_seq: Array,
    stats: RidgeStats | None = None,
    res_state: Array | None = None,
    spinup: int = 0,
    block_size: int = 1000,
    multi_sequence: bool = False,
) -> tuple[RidgeStats, Array]:
    """Teacher force a controller in blocks and accumulate ridge statistics.

    Controller counterpart of ``orc.forecaster.accumulate_RCForecaster``: call it
    on consecutive segments of data that does not fit in device memory, passing
    ``stats`` and ``res_state`` along, then fit with
    ``orc.utils.regressions.fit_readout_from_stats``. The reservoir state after
    consuming ``(train_seq[i], control_seq[i])`` is paired with ``target_seq[i]``.

    Parameters
    ----------
    model : RCControllerBase
        Controller to accumulate statistics for.
    train_seq : Array
        Input segment, (shape=(seq_len, data_dim)), or
        (shape=(n_traj, seq_len, data_dim)) when ``multi_sequence=True``.
    control_seq : Array
        Control inputs aligned with ``train_seq``,
        (shape=(seq_len, control_dim)) or (shape=(n_traj, seq_len, control_dim)).
    target_seq : Array
        Targets aligned with ``train_seq`` (same shape).
    stats : RidgeStats, optional
        Statistics from previous segments. If None, starts from zero.
    res_state : Array, optional
        Reservoir state to start from. If None, uses
        ``model.driver.default_state()`` (tiled across trajectories when
        ``multi_sequence=True``).
    spinup : int
        Number of leading steps of this segment that only advance the reservoir.
    block_size : int
        Time steps forced per block.
    multi_sequence : bool
        If True, all sequences carry a leading trajectory axis.

    Returns
    -------
    stats : RidgeStats
        Updated ridge statistics.
    res_state : Array
        Reservoir state after consuming the whole segment.
    """
    _check_block_args(spinup, block_size)
    if train_seq.shape != target_seq.shape:
        raise ValueError("train_seq and target_seq must have the same shape.")
    t_axis = 1 if multi_sequence else 0
    if train_seq.shape[: t_axis + 1] != control_seq.shape[: t_axis + 1]:
        raise ValueError("train_seq and control_seq must have the same length.")
    if res_state is None:
        res_state = _default_initial_state(model, train_seq, multi_sequence)
    return _stream_ridge_stats(
        model.force,
        model.readout,
        (train_seq, control_seq),
        target_seq,
        res_state,
        stats,
        spinup,
        block_size,
        multi_sequence,
    )


def train_RCController_streaming(
    model: VariableRCController,
    train_seq: Array,
    control_seq: Array,
    target_seq: Array | None = None,
    spinup: int = 0,
    initial_res_state: Array | None = None,
    beta: float = 8e-8,
    block_size: int = 1000,
    batch_size: int | None = None,
    multi_sequence: bool = False,
) -> tuple[VariableRCController, Array]:
    """Memory-efficient training of a controller by streaming ridge regression.

    Fits the same readout as ``train_RCController`` (up to floating point)
    without storing the full sequence of reservoir states; see
    ``orc.forecaster.train_RCForecaster_streaming`` for details. Only the final
    reservoir state is returned (equal to ``R[-1]`` of ``train_RCController``).

    Parameters
    ----------
    model : RCControllerBase
        Controller to train.
    train_seq : Array
        Training input sequence, (shape=(seq_len, data_dim)), or
        (shape=(n_traj, seq_len, data_dim)) when ``multi_sequence=True``.
    control_seq : Array
        Control input sequence, (shape=(seq_len, control_dim)), or
        (shape=(n_traj, seq_len, control_dim)).
    target_seq : Array, optional
        Target sequence. If None, defaults to ``train_seq[1:]``
        (``train_seq[:, 1:]`` for multi-sequence).
    spinup : int
        Initial transient of reservoir states to discard per trajectory.
    initial_res_state : Array, optional
        Initial reservoir state. If None, uses ``model.driver.default_state()``.
    beta : float
        Tikhonov regularization parameter.
    block_size : int
        Time steps forced per block.
    batch_size : int, optional
        Number of parallel reservoirs solved at once in the final ridge
        regression. If None (default), all at once.
    multi_sequence : bool
        If True, all sequences carry a leading trajectory axis.

    Returns
    -------
    model : RCControllerBase
        Trained model.
    final_res_state : Array
        Reservoir state after the whole training sequence (with a leading
        trajectory axis for multi-sequence).
    """
    _check_block_args(spinup, block_size)
    _check_lengths(train_seq, control_seq, spinup, multi_sequence)
    if initial_res_state is None:
        initial_res_state = _default_initial_state(model, train_seq, multi_sequence)

    tot_seq, tot_control_seq, target_seq = _training_sequences(
        train_seq, control_seq, target_seq, multi_sequence
    )
    t_axis = 1 if multi_sequence else 0
    n_pairs = target_seq.shape[t_axis]

    def head(a):
        return jax.lax.slice_in_dim(a, 0, n_pairs, axis=t_axis)

    def tail(a):
        return jax.lax.slice_in_dim(a, n_pairs, n_pairs + 1, axis=t_axis)

    stats, res_state = _stream_ridge_stats(
        model.force,
        model.readout,
        (head(tot_seq), head(tot_control_seq)),
        target_seq,
        initial_res_state,
        None,
        spinup,
        block_size,
        multi_sequence,
    )
    # One more step so the returned state matches R[-1] of train_RCController.
    force = eqx.filter_vmap(model.force) if multi_sequence else model.force
    states = force(tail(tot_seq), tail(tot_control_seq), res_state)
    final_res_state = states[:, -1] if multi_sequence else states[-1]

    model = fit_readout_from_stats(model, stats, beta, batch_size)
    return model, final_res_state
