"""Ballpark training time for Arcomano-style parallel reservoirs with ORC.

Trains ``--regions`` reservoirs (one per spatial region, as in Arcomano et al.
2022/2023) of size ``--res-dim`` on ``--steps`` time steps with
``orc.forecaster.train_RCForecaster_streaming``, and splits the regions evenly
across every visible JAX device (GPUs, TPU cores, or the CPU). As in the paper,
only the linear readouts are trained, by ridge regression.

The inputs are random numbers, so this measures cost, not forecast skill.

Regions are trained in groups of ``--batch``: each group is one parallel
forecaster with ``chunks=batch``, whose ``RᵀR`` (``batch x res_dim²`` floats)
must fit on a device. Within a group, reservoir states are never stored in
full: the streaming trainer forces ``--block`` steps at a time and folds them
into ``RᵀR`` and ``RᵀY``.

Examples
--------
Full size on all visible GPUs:
    python examples/benchmark_streaming.py

Quick smoke test on a laptop:
    python examples/benchmark_streaming.py --regions 4 --res-dim 500 --steps 2000 \
        --batch 4

CPU, pretending to have 2 devices (tests the multi-device path):
    XLA_FLAGS=--xla_force_host_platform_device_count=2 JAX_PLATFORMS=cpu \
        python examples/benchmark_streaming.py --regions 4 --res-dim 500 \
        --steps 2000 --batch 2
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--regions", type=int, default=1152, help="number of reservoirs")
p.add_argument("--res-dim", type=int, default=6000, help="units per reservoir")
# Arcomano et al. 2023: 2x2 columns per region x 34 values (4 fields x 8 levels,
# log ps, precip) = 136 outputs; inputs come from a 4x4-column footprint, about 544
# values, modelled here as 136 local + 204 halo values on each side.
p.add_argument("--local-dim", type=int, default=136, help="variables per region")
p.add_argument("--halo", type=int, default=204, help="neighbour inputs per side")
# Jan 1981 to Dec 2006 at the 6 h model step is ~37,900 steps per series. Arcomano
# et al. (2022, JAMES) train on hourly ERA5 as 6 interleaved 6-hourly series (offset
# by 1 h). --series 6 reproduces that: 6 trajectories per region sharing one readout.
p.add_argument("--steps", type=int, default=38_000, help="6-hourly steps per series")
p.add_argument("--series", type=int, default=1, help="interleaved series (paper: 6)")
p.add_argument("--spinup", type=int, default=100, help="steps discarded first")
p.add_argument("--block", type=int, default=500, help="steps per RᵀR update")
p.add_argument("--batch", type=int, default=48, help="regions per device at once")
p.add_argument("--density", type=float, default=0.001, help="W_r density (κ=6/6000)")
p.add_argument("--beta", type=float, default=1e-5, help="ridge parameter")
p.add_argument("--x64", action="store_true", help="float64 instead of float32")
args = p.parse_args()

import jax  # noqa: E402

if args.x64:
    jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import orc  # noqa: E402

DT = jnp.float64 if args.x64 else jnp.float32
N, D = args.res_dim, args.local_dim


class ParallelForecaster(orc.forecaster.RCForecasterBase):
    """Parallel ESN with a halo embedding and linear readouts per region."""


def build(b, seed):
    """One parallel forecaster covering ``b`` regions."""
    driver = orc.drivers.ParallelESNDriver(
        res_dim=N, chunks=b, density=args.density, dtype=DT, seed=seed
    )
    embedding = orc.embeddings.ParallelLinearEmbedding(
        in_dim=b * D,
        res_dim=N,
        scaling=0.1,
        dtype=DT,
        chunks=b,
        locality=args.halo,
        seed=seed + 100_000,
    )
    readout = orc.readouts.ParallelLinearReadout(
        out_dim=b * D, res_dim=N, chunks=b, dtype=DT
    )
    return ParallelForecaster(driver, readout, embedding, chunks=b, dtype=DT)


def ready(tree):
    """Block until every array in ``tree`` is computed."""
    return jax.block_until_ready(eqx.filter(tree, eqx.is_array))


def run_device(dev, regions):
    """Train the given regions on one device, batch by batch; return timings."""
    t = {"init": 0.0, "train": 0.0}
    multi = args.series > 1
    train = eqx.filter_jit(
        lambda m, u: orc.forecaster.train_RCForecaster_streaming(
            m,
            u,
            spinup=args.spinup,
            beta=args.beta,
            block_size=args.block,
            batch_size=1,  # one Cholesky at a time keeps the solve's memory low
            multi_sequence=multi,
        )
    )
    with jax.default_device(dev):
        # Equal-sized batches, so no batch is too small for the halo to wrap.
        n_batches = -(-len(regions) // args.batch)
        for batch in np.array_split(regions, n_batches):
            b = len(batch)
            if b * D < args.halo:
                raise ValueError("Each batch needs b * local_dim >= halo.")
            seed = int(batch[0])

            t0 = time.perf_counter()
            model = build(b, seed)
            shape = (args.series, args.steps + 1, b * D)
            data = jax.random.normal(jax.random.key(seed), shape, DT)
            ready((model, data))
            t1 = time.perf_counter()
            ready(train(model, data if multi else data[0]))
            t2 = time.perf_counter()

            t["init"] += t1 - t0
            t["train"] += t2 - t1
            del data
    return dev, len(regions), t


def main():
    """Split regions over devices, train, and report timings."""
    devs = jax.devices()
    splits = np.array_split(np.arange(args.regions), len(devs))
    bytes_ = 8 if args.x64 else 4
    samples = args.series * (args.steps - args.spinup)
    print(f"JAX {jax.__version__}, {len(devs)} x {devs[0].device_kind}")
    print(
        f"{args.regions} reservoirs x {N} units, {args.series} series x "
        f"{args.steps} steps = {samples} samples, {DT.__name__}"
    )
    print(
        f"~{max(len(s) for s in splits)} regions per device, batch {args.batch}; "
        f"RᵀR per batch ≈ {args.batch * N * N * bytes_ / 1e9:.1f} GB"
    )

    t0 = time.perf_counter()
    with ThreadPoolExecutor(len(devs)) as ex:
        results = list(ex.map(run_device, devs, splits))
    wall = time.perf_counter() - t0

    for dev, n, t in results:
        parts = ", ".join(f"{k} {v:.1f}s" for k, v in t.items())
        print(f"  {dev}: {n} regions | {parts}")
    flops = 2 * samples * N * N * args.regions  # RᵀR dominates
    print(f"Wall time: {wall:.1f} s  ({wall / 60:.1f} min), compile included")
    print(
        f"RᵀR work: {flops / 1e15:.2f} PFLOP -> "
        f"{flops / wall / 1e12:.1f} TFLOP/s over the whole run"
    )


if __name__ == "__main__":
    main()
