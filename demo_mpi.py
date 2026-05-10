"""
MPI-parallel MPAS Shallow Water Model demo.
Outputs per-rank log files to ./logs/ directory.

Usage:
    mpiexec -np 4 python src/demo_mpi.py
"""
import os
import sys
import time as time_module
import numpy as np
from mpi4py import MPI

from model_mpi import MPASShallowWaterModelMPI


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    nprocs = comm.Get_size()

    # Setup log file
    log_dir = os.path.join(os.path.dirname(__file__), '..', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f'rank_{rank:03d}.log')
    logfile = open(log_path, 'w', encoding='utf-8')

    def log(msg):
        line = f"[R{rank}] {msg}"
        logfile.write(line + '\n')
        logfile.flush()
        print(line, flush=True)

    log(f"MPI demo start, {nprocs} ranks")

    # ---- Config ----
    config = {
        'H_bg': 1000.0, 'g': 9.80616, 'omega': 7.292e-5,
        'nu_h': 5.0e4, 'nu_bih': 5.0e10,
        'h_max': 100.0, 'u_max': 80.0,
    }

    # ---- Init ----
    mesh_file = os.path.join(os.path.dirname(__file__), '..', 'mesh_2562.nc')
    log(f"Mesh: {mesh_file}")
    model = MPASShallowWaterModelMPI(mesh_file, config=config, comm=comm)
    model.verbose = False  # suppress per-step prints, we log manually
    model.set_gaussian_pulse(amplitude=20.0, width=1.2e6)

    dd = model.dd
    log(f"Partition: cells={dd.nCellsOwned}o+{dd.nGhostCells}g  "
        f"edges={dd.nEdgesOwned}o+{dd.nGhostEdges}g  "
        f"vertices={dd.nVerticesOwned}o+{dd.nGhostVertices}g  "
        f"neighbors={sorted(set(dd.cell_send.keys())|set(dd.cell_recv.keys()))}")

    # ---- Time stepping ----
    dt = 300.0
    n_steps = 10

    log(f"Starting {n_steps} steps, dt={dt}s")
    comm.Barrier()
    t0 = time_module.perf_counter()

    for i in range(n_steps):
        t_step = time_module.perf_counter()
        diag = model.step_rk3_ffsi(dt)
        model.check_nan()
        elapsed = time_module.perf_counter() - t_step

        log(f"step={model.step_count:4d}  t={model.time/3600:6.2f}h  "
            f"E={diag['energy']:.6e}  M={diag['mass']:.6e}  "
            f"wall={elapsed:.3f}s")

    t_total = time_module.perf_counter() - t0
    comm.Barrier()

    # ---- Summary ----
    energy, ke, pe = model.compute_global_energy()
    mass = model.compute_global_mass()

    log(f"DONE. {n_steps} steps in {t_total:.2f}s ({t_total/n_steps:.2f}s/step)")
    log(f"Final: E={energy:.6e}  KE={ke:.6e}  PE={pe:.6e}  Mass={mass:.6e}")
    log(f"Energy drift: {(energy - diag['energy'])/diag['energy']*100:.6f}% from last step")
    log(f"Throughput: {n_steps*dt/t_total:.0f} sim-seconds / wall-second")

    logfile.close()
    print(f"[R{rank}] Log saved to {log_path}", flush=True)


if __name__ == "__main__":
    main()
