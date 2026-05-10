"""
MPI-Parallel MPAS Shallow Water Model.

Same RK3-FFSI algorithm as the serial model, but with MPI domain decomposition.
Halo exchanges are handled automatically by LocalOperators before each compute.
"""
import numpy as np

from parallel import DomainDecomposition, LocalOperators
from Operator import SphericalOperators


class MPASShallowWaterModelMPI:
    """MPI-parallel shallow water model on spherical Voronoi C-grid."""

    def __init__(self, mesh_file, config=None, comm=None):
        from mpi4py import MPI
        self.comm = comm or MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.nprocs = self.comm.Get_size()

        self.cfg = config or {}
        self.step_count = 0
        self.time = 0.0
        self.g = float(self.cfg.get('gravity', 9.80616))
        self.omega = float(self.cfg.get('omega', 7.292e-5))
        self.radius = float(self.cfg.get('radius', 6371229.0))
        self.H_bg = float(self.cfg.get('H_bg', 1000.0))
        self.nu_h = float(self.cfg.get('nu_h', 5.0e4))
        self.nu_bih = float(self.cfg.get('nu_bih', 5.0e10))
        self.h_max = float(self.cfg.get('h_max', 100.0))
        self.u_max = float(self.cfg.get('u_max', 80.0))
        self.verbose = (self.rank == 0)

        # All ranks read the full mesh, then build local partition
        ops_global = SphericalOperators(mesh_file)
        self.dd = DomainDecomposition(ops_global, self.comm)
        self.ops = LocalOperators(self.dd)

        # State vectors sized for local+ghost
        self.h = np.zeros(self.ops.nCellsLocal, dtype=np.float64)
        self.u = np.zeros(self.ops.nEdgesLocal, dtype=np.float64)

        self._precompute_coriolis()
        self._precompute_background()

    # =================================================================
    # Precomputation
    # =================================================================

    def _precompute_coriolis(self):
        self.f_vertex = (2.0 * self.omega
                         * np.sin(self.ops.latVertex)).astype(np.float64)
        self.f_edge = self.ops.interpolate_vertex_to_edge(self.f_vertex)
        self.f_cell = (2.0 * self.omega
                       * np.sin(self.ops.latCell)).astype(np.float64)

    def _precompute_background(self):
        self.H_cell = np.full(self.ops.nCellsLocal, self.H_bg, dtype=np.float64)
        self.H_edge = np.full(self.ops.nEdgesLocal, self.H_bg, dtype=np.float64)

    # =================================================================
    # Owned-only view helpers
    # =================================================================

    def _h_owned(self, h=None):
        """Return only the owned portion of h."""
        if h is None:
            h = self.h
        return h[:self.dd.nCellsOwned]

    def _u_owned(self, u=None):
        if u is None:
            u = self.u
        return u[:self.dd.nEdgesOwned]

    # =================================================================
    # Biharmonic viscosity
    # =================================================================

    def _compute_biharmonic_viscosity(self, u):
        div_u = self.ops.compute_divergence(u)
        grad_div = self.ops.compute_gradient(div_u)
        lap_div = self.ops.compute_divergence(grad_div)
        grad_lap_div = self.ops.compute_gradient(lap_div)
        du_bih = -self.nu_bih * grad_lap_div
        return du_bih.astype(np.float64)

    # =================================================================
    # Diagnostics
    # =================================================================

    def compute_diagnostics(self, h=None, u=None):
        if h is None:
            h = self.h
        if u is None:
            u = self.u

        h_total = self.H_bg + h
        h_edge = self.ops.interpolate_cell_to_edge(h_total)
        zeta = self.ops.compute_curl(u)
        abs_vort = zeta + self.f_vertex
        ke = self.ops.compute_kinetic_energy_trisk(u)
        u_tan = self.ops.reconstruct_tangential_velocity(u)
        div = self.ops.compute_divergence(h_edge * u)
        pe = 0.5 * self.g * h ** 2

        return {
            'h_total': h_total,
            'h_edge': h_edge,
            'zeta': zeta,
            'abs_vort': abs_vort,
            'ke': ke,
            'u_tan': u_tan,
            'div': div,
            'pe': pe
        }

    def compute_global_energy(self):
        """Compute total energy across all ranks."""
        diag = self.compute_diagnostics()
        # Only sum over OWNED cells (ghost cells are duplicates)
        n_owned = self.dd.nCellsOwned
        ke_local = float(np.sum(diag['ke'][:n_owned] * self.ops.areaCell[:n_owned]))
        pe_local = float(np.sum(diag['pe'][:n_owned] * self.ops.areaCell[:n_owned]))
        ke = self.dd.global_sum(ke_local)
        pe = self.dd.global_sum(pe_local)
        return ke + pe, ke, pe

    def compute_global_mass(self):
        """Compute total mass across all ranks."""
        n_owned = self.dd.nCellsOwned
        h_total = self.H_bg + self.h
        mass_local = float(np.sum(h_total[:n_owned] * self.ops.areaCell[:n_owned]))
        return self.dd.global_sum(mass_local)

    # =================================================================
    # Slow tendencies
    # =================================================================

    def compute_slow_tendencies(self, h, u):
        h_prime_edge = self.ops.interpolate_cell_to_edge(h)
        flux_prime = h_prime_edge * u
        dh_slow = -self.ops.compute_divergence(flux_prime)

        zeta = self.ops.compute_curl(u)
        abs_vort = zeta + self.f_vertex
        abs_vort_edge = self.ops.interpolate_vertex_to_edge(abs_vort)
        u_tan = self.ops.reconstruct_tangential_velocity(u)
        vorticity_flux = abs_vort_edge * u_tan

        ke = self.ops.compute_kinetic_energy_trisk(u)
        grad_ke = self.ops.compute_gradient(ke)
        du_slow = -vorticity_flux - grad_ke

        grad_h = self.ops.compute_gradient(h)
        lap_h = self.ops.compute_divergence(grad_h)
        dh_slow += self.nu_h * lap_h

        du_bih = self._compute_biharmonic_viscosity(u)
        du_slow += du_bih

        return dh_slow, du_slow

    # =================================================================
    # Limiters
    # =================================================================

    def apply_limiters(self, h, u):
        h = np.clip(h, -self.h_max, self.h_max)
        u = np.clip(u, -self.u_max, self.u_max)
        return h, u

    # =================================================================
    # Implicit fast wave solve (Helmholtz)
    # =================================================================

    def solve_implicit_fast(self, h_star, u_star, dt, theta=0.5):
        if not np.all(np.isfinite(h_star)) or not np.all(np.isfinite(u_star)):
            bad_h = np.sum(~np.isfinite(h_star))
            bad_u = np.sum(~np.isfinite(u_star))
            raise RuntimeError(
                f"[Rank {self.rank}] Pre-Helmholtz NaN at step {self.step_count}: "
                f"h_star bad={bad_h}, u_star bad={bad_u}."
            )

        alpha = float(theta * dt * dt * self.g * self.H_bg)
        div_u_star = self.ops.compute_divergence(u_star)
        rhs = (h_star - dt * self.H_bg * div_u_star).astype(np.float64)

        h = np.asarray(h_star, dtype=np.float64).copy()
        omega = 0.5
        n_richardson = 50

        for i in range(n_richardson):
            grad_h = self.ops.compute_gradient(h)
            div_grad = self.ops.compute_divergence(grad_h)
            residual = rhs - (h - alpha * div_grad)
            h += omega * residual

        if not np.all(np.isfinite(h)):
            raise RuntimeError(
                f"[Rank {self.rank}] Helmholtz NaN at step {self.step_count}."
            )

        grad_h_new = self.ops.compute_gradient(h)
        u_new = u_star - dt * self.g * grad_h_new

        return h, u_new

    # =================================================================
    # Time stepping (RK3 + FFSI)
    # =================================================================

    def step_rk3_ffsi(self, dt):
        h0, u0 = self.h.copy(), self.u.copy()

        b = [1.0 / 3.0, 1.0 / 2.0, 1.0]
        h_stage, u_stage = h0.copy(), u0.copy()

        for stage in range(3):
            dh_s, du_s = self.compute_slow_tendencies(h_stage, u_stage)
            dt_stage = dt * b[stage]
            h_star = h0 + dt_stage * dh_s
            u_star = u0 + dt_stage * du_s
            h_stage, u_stage = self.solve_implicit_fast(h_star, u_star, dt_stage)

        self.h = h_stage
        self.u = u_stage
        self.time += dt
        self.step_count += 1

        return self._check_diagnostics()

    def _check_diagnostics(self):
        energy, ke, pe = self.compute_global_energy()
        mass = self.compute_global_mass()
        if self.verbose:
            print(f"[Step {self.step_count:04d}] t={self.time / 3600:7.2f}h  "
                  f"Energy={energy:.6e}  Mass={mass:.6e}  "
                  f"KE={ke:.4e}  PE={pe:.4e}", flush=True)
        return {'energy': energy, 'mass': mass}

    def check_nan(self):
        n_owned_c = self.dd.nCellsOwned
        n_owned_e = self.dd.nEdgesOwned
        if not np.all(np.isfinite(self.h[:n_owned_c])):
            bad = np.sum(~np.isfinite(self.h[:n_owned_c]))
            raise RuntimeError(f"[Rank {self.rank}] NaN in h at step {self.step_count}: {bad} bad")
        if not np.all(np.isfinite(self.u[:n_owned_e])):
            bad = np.sum(~np.isfinite(self.u[:n_owned_e]))
            raise RuntimeError(f"[Rank {self.rank}] NaN in u at step {self.step_count}: {bad} bad")

    # =================================================================
    # Initial conditions (applied to owned cells, then halo exchanged)
    # =================================================================

    def set_gaussian_pulse(self, amplitude=20.0, lon_c=np.pi, lat_c=0.0, width=1.2e6):
        width_rad = width / self.radius
        dlon = self.ops.lonCell - lon_c
        dlon = (dlon + np.pi) % (2.0 * np.pi) - np.pi
        dlat = self.ops.latCell - lat_c
        dist = np.sqrt((dlon * np.cos(lat_c)) ** 2 + dlat ** 2)
        self.h = (amplitude * np.exp(-(dist / width_rad) ** 2)).astype(np.float64)
        self.u = np.zeros(self.ops.nEdgesLocal, dtype=np.float64)
        self.time = 0.0
        self.step_count = 0

    def set_geostrophic_jet(self, u0=10.0):
        lat_c = self.ops.latCell
        h_eq = -(self.radius * self.omega * u0 / self.g) * np.sin(lat_c) ** 2
        self.h = (h_eq - np.mean(h_eq)).astype(np.float64)
        self.u = np.zeros(self.ops.nEdgesLocal, dtype=np.float64)
        self.time = 0.0
        self.step_count = 0

    def set_random_noise(self, h_amp=0.5, u_amp=0.05, seed=42):
        # Use different seed per rank to avoid correlation
        np.random.seed(seed + self.rank)
        self.h = (h_amp * (2.0 * np.random.rand(self.ops.nCellsLocal) - 1.0)).astype(np.float64)
        self.u = (u_amp * (2.0 * np.random.rand(self.ops.nEdgesLocal) - 1.0)).astype(np.float64)
        self.time = 0.0
        self.step_count = 0
