"""
MPI-parallel MPAS demo: 20-hour simulation with hourly output and final plots.

Usage:
    mpiexec -np N python src/demo_viz.py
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

    # Output directories
    base_dir = os.path.dirname(__file__)
    snap_dir = os.path.join(base_dir, '..', 'output', 'snapshots')
    plot_dir = os.path.join(base_dir, '..', 'output', 'plots')
    log_dir = os.path.join(base_dir, '..', 'logs')
    for d in [snap_dir, plot_dir, log_dir]:
        os.makedirs(d, exist_ok=True)

    # Per-rank log
    logfile = open(os.path.join(log_dir, f'viz_rank{rank:03d}.log'), 'w', encoding='utf-8')

    def log(msg):
        line = f"[R{rank}][t={model.time/3600:.2f}h] {msg}"
        logfile.write(line + '\n')
        logfile.flush()

    # ---- Init ----
    config = {
        'H_bg': 1000.0, 'g': 9.80616, 'omega': 7.292e-5,
        'nu_h': 5.0e4, 'nu_bih': 5.0e10,
        'h_max': 100.0, 'u_max': 80.0,
    }
    mesh_file = os.path.join(base_dir, '..', 'mesh_2562.nc')

    model = MPASShallowWaterModelMPI(mesh_file, config=config, comm=comm)
    model.set_gaussian_pulse(amplitude=20.0, width=1.2e6)
    model.verbose = False

    log(f"Init done. {nprocs} ranks, "
        f"cells={model.dd.nCellsOwned}o+{model.dd.nGhostCells}g, "
        f"edges={model.dd.nEdgesOwned}o+{model.dd.nGhostEdges}g")

    # ---- Time stepping ----
    dt = 300.0                 # 5 minutes
    total_hours = 20.0         # 20 simulated hours
    n_steps = int(total_hours * 3600 / dt)  # 240 steps
    output_interval = int(3600 / dt)        # every hour = 12 steps

    log(f"Starting: {n_steps} steps (dt={dt}s, {total_hours}h), "
        f"output every {output_interval} steps")

    comm.Barrier()
    t_start = time_module.perf_counter()
    energy0 = None

    for i in range(n_steps):
        diag = model.step_rk3_ffsi(dt)
        model.check_nan()

        if energy0 is None:
            energy0 = diag['energy']

        is_output_step = ((i + 1) % output_interval == 0) or (i == n_steps - 1)

        if is_output_step:
            # Gather global diagnostics to rank 0
            diag_local = model.compute_diagnostics()
            diag_local['h'] = model.h
            diag_local['u'] = model.u

            global_diag = model.dd.gather_diagnostics(diag_local)
            h_global = model.dd.gather_cell_field(model.h)
            u_global = model.dd.gather_edge_field(model.u)

            if rank == 0:
                hour = int(model.time / 3600 + 0.5)
                fname = os.path.join(snap_dir, f'snapshot_{hour:03d}h.npz')
                np.savez_compressed(fname,
                    time=model.time,
                    step=model.step_count,
                    energy=diag['energy'],
                    mass=diag['mass'],
                    h=h_global,
                    u=u_global,
                    h_total=global_diag.get('h_total'),
                    zeta=global_diag.get('zeta'),
                    ke=global_diag.get('ke'),
                    pe=global_diag.get('pe'),
                    abs_vort=global_diag.get('abs_vort'),
                    u_tan=global_diag.get('u_tan'),
                    div=global_diag.get('div'),
                )
                elapsed = time_module.perf_counter() - t_start
                de_rel = (diag['energy'] - energy0) / energy0 * 100.0
                print(f"[Save] t={model.time/3600:5.1f}h  step={model.step_count:4d}  "
                      f"E={diag['energy']:.6e}  dE/E0={de_rel:+.4f}%  "
                      f"wall={elapsed:.1f}s  -> {fname}", flush=True)

        if rank == 0 and (i + 1) % (output_interval * 5) == 0:
            elapsed = time_module.perf_counter() - t_start
            remaining = (elapsed / (i + 1)) * (n_steps - i - 1)
            print(f"[Progress] step {i+1}/{n_steps} ({100*(i+1)/n_steps:.0f}%), "
                  f"elapsed={elapsed:.0f}s, eta={remaining:.0f}s", flush=True)

    t_total = time_module.perf_counter() - t_start
    comm.Barrier()

    # ---- Summary ----
    energy, ke, pe = model.compute_global_energy()
    mass = model.compute_global_mass()

    log(f"DONE. {n_steps} steps in {t_total:.0f}s ({t_total/n_steps:.1f}s/step)")
    log(f"Final: E={energy:.6e}  Mass={mass:.6e}  dE/E0={(energy-energy0)/energy0*100:.4f}%")

    logfile.close()

    # ---- Plotting (rank 0 only) ----
    if rank == 0:
        print("\n" + "=" * 60)
        print("Generating plots...")
        print("=" * 60, flush=True)
        plot_snapshots(snap_dir, plot_dir, mesh_file)


def plot_snapshots(snap_dir, plot_dir, mesh_file):
    """Load snapshots and create dashboard plots using visualizer."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visualizer import MPASVisualizer
    from model import MPASShallowWaterModel

    # Create a dummy serial model for the visualizer
    model_s = MPASShallowWaterModel(mesh_file)
    viz = MPASVisualizer(model_s)

    # Find all snapshots
    snap_files = sorted(
        [f for f in os.listdir(snap_dir) if f.startswith('snapshot_') and f.endswith('.npz')],
        key=lambda x: int(x.split('_')[1].replace('h.npz', ''))
    )

    print(f"Found {len(snap_files)} snapshots: {snap_files}")

    for sf in snap_files:
        data = np.load(os.path.join(snap_dir, sf))
        t_hours = float(data['time']) / 3600.0
        h = data['h']
        u = data['u']

        print(f"  Plotting t={t_hours:.1f}h...", flush=True)

        # Set model state to this snapshot
        model_s.h = h
        model_s.u = u
        model_s.time = float(data['time'])
        model_s.step_count = int(data['step'])

        # Generate dashboard
        out_path = os.path.join(plot_dir, f'dashboard_{int(t_hours):03d}h.png')
        viz.plot_dashboard(save_path=out_path, dpi=120)

    # ---- Energy time series ----
    print("  Energy time series...", flush=True)
    times_h = []
    energies = []
    for sf in snap_files:
        data = np.load(os.path.join(snap_dir, sf))
        times_h.append(float(data['time']) / 3600.0)
        energies.append(float(data['energy']))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(times_h, energies, 'o-', color='darkgreen', markersize=4, linewidth=1.2)
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Total Energy (J)')
    ax.set_title('Energy Conservation')
    ax.grid(True, linestyle='--', alpha=0.4)

    if len(energies) > 1:
        e0 = energies[0]
        de_pct = [(e - e0) / e0 * 100 for e in energies]
        ax2 = ax.twinx()
        ax2.plot(times_h, de_pct, '--', color='crimson', alpha=0.5, label='dE/E0 %')
        ax2.set_ylabel('Relative Drift (%)', color='crimson')
        ax2.tick_params(axis='y', labelcolor='crimson')

    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, 'energy_series.png'), dpi=150)
    plt.close(fig)
    print(f"  Energy plot saved.", flush=True)

    # ---- Mass time series ----
    masses = []
    for sf in snap_files:
        data = np.load(os.path.join(snap_dir, sf))
        masses.append(float(data['mass']))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(times_h, masses, 'o-', color='navy', markersize=4, linewidth=1.2)
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Total Mass')
    ax.set_title('Mass Conservation')
    ax.grid(True, linestyle='--', alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, 'mass_series.png'), dpi=150)
    plt.close(fig)

    print(f"All plots saved to {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
