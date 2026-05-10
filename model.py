import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
import inspect
from Operator import SphericalOperators


# =====================================================================
# 核心模型
# =====================================================================
class MPASShallowWaterModel:
    def __init__(self, mesh_file, config=None):
        self.cfg = config or {}
        self.g = float(self.cfg.get('gravity', 9.80616))
        self.omega = float(self.cfg.get('omega', 7.292e-5))
        self.radius = float(self.cfg.get('radius', 6371229.0))
        self.H_bg = float(self.cfg.get('H_bg', 1000.0))

        self.nu_h = float(self.cfg.get('nu_h', 5.0e4))
        # -------- 新增：双调和粘性系数 (m^4/s) --------
        self.nu_bih = float(self.cfg.get('nu_bih', 5.0e10))
        # ------------------------------------------------
        self.h_max = float(self.cfg.get('h_max', 100.0))
        self.u_max = float(self.cfg.get('u_max', 80.0))

        self.verbose = False

        self.ops = SphericalOperators(mesh_file)
        self.h = np.zeros(self.ops.nCells, dtype=np.float64)
        self.u = np.zeros(self.ops.nEdges, dtype=np.float64)
        self.time = 0.0
        self.step_count = 0

        self._precompute_coriolis()
        self._precompute_background()

    def _precompute_coriolis(self):
        self.f_vertex = (2.0 * self.omega * np.sin(self.ops.latVertex)).astype(np.float64)
        self.f_edge = self.ops.interpolate_vertex_to_edge(self.f_vertex)
        self.f_cell = (2.0 * self.omega * np.sin(self.ops.latCell)).astype(np.float64)

    def _precompute_background(self):
        self.H_cell = np.full(self.ops.nCells, self.H_bg, dtype=np.float64)
        self.H_edge = np.full(self.ops.nEdges, self.H_bg, dtype=np.float64)

    # -------- 新增：双调和粘性计算 --------
    def _compute_biharmonic_viscosity(self, u):
        """
        对 edge 法向速度 u 计算 grad-div 型双调和粘性项：
            du_bih = -nu_bih * grad( div( grad( div(u) ) ) )
        等价于 -nu_bih * ∇(∇·∇(∇·u))，主要抑制速度的散度噪声（网格尺度振荡）。
        所有中间场均为有限体积离散下的标准 TRiSK 算子链。
        """
        # Step 1: div(u)  @ Cells   (量纲: 1/s)
        div_u = self.ops.compute_divergence(u)
        # Step 2: grad(div_u) @ Edges   (量纲: 1/(m·s))
        grad_div = self.ops.compute_gradient(div_u)
        # Step 3: div(grad_div) @ Cells   (量纲: 1/(m²·s))  → 这是 div(u) 的 Laplacian
        lap_div = self.ops.compute_divergence(grad_div)
        # Step 4: grad(lap_div) @ Edges   (量纲: 1/(m³·s))  → 即 ∇(∇²(div(u)))
        grad_lap_div = self.ops.compute_gradient(lap_div)
        # Step 5: 乘以系数并取负号，得到粘性倾向 (量纲: m/s²)
        du_bih = -self.nu_bih * grad_lap_div
        return du_bih.astype(np.float64)
    # --------------------------------------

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

        # -------- 新增：动量方程加入双调和粘性 --------
        du_bih = self._compute_biharmonic_viscosity(u)
        du_slow += du_bih
        # ---------------------------------------------

        return dh_slow, du_slow

    def apply_limiters(self, h, u):
        h = np.clip(h, -self.h_max, self.h_max)
        u = np.clip(u, -self.u_max, self.u_max)
        return h, u

    def solve_implicit_fast(self, h_star, u_star, dt, theta=0.5):
        if not np.all(np.isfinite(h_star)) or not np.all(np.isfinite(u_star)):
            bad_h = np.sum(~np.isfinite(h_star))
            bad_u = np.sum(~np.isfinite(u_star))
            raise RuntimeError(
                f"Pre-Helmholtz NaN detected at step {self.step_count}: "
                f"h_star bad={bad_h}, u_star bad={bad_u}."
            )

        alpha = float(theta * dt * dt * self.g * self.H_bg)
        div_u_star = self.ops.compute_divergence(u_star)
        rhs = (h_star - dt * self.H_bg * div_u_star).astype(np.float64)
        n_cells = int(self.ops.nCells)

        def _safe_helmholtz_mv(x):
            x_flat = np.asarray(x, dtype=np.float64).ravel()
            grad_h = self.ops.compute_gradient(x_flat)
            div_grad_h = self.ops.compute_divergence(grad_h)
            return (x_flat - alpha * div_grad_h).astype(np.float64)

        A = LinearOperator(
            shape=(n_cells, n_cells),
            matvec=_safe_helmholtz_mv,
            dtype=np.float64
        )

        x0 = np.asarray(h_star, dtype=np.float64).ravel()

        cg_iters = [0]

        def _cg_callback(xk):
            cg_iters[0] += 1

        cg_sig = inspect.signature(cg)
        cg_kwargs = {
            'x0': x0,
            'maxiter': min(1000, n_cells),
            'callback': _cg_callback
        }
        if 'tol' in cg_sig.parameters:
            cg_kwargs['tol'] = 1e-9
        else:
            cg_kwargs['rtol'] = 1e-9
            cg_kwargs['atol'] = 0.0

        try:
            h_new, info = cg(A, rhs, **cg_kwargs)
            h_new = np.asarray(h_new, dtype=np.float64).ravel()

            if info != 0 or not np.all(np.isfinite(h_new)):
                h_new = self._helmholtz_richardson(rhs, x0, alpha)

        except Exception:
            h_new = self._helmholtz_richardson(rhs, x0, alpha)

        if not np.all(np.isfinite(h_new)):
            raise RuntimeError(
                f"Helmholtz NaN at step {self.step_count}. "
                f"rhs range=[{np.nanmin(rhs):.3e},{np.nanmax(rhs):.3e}], "
                f"alpha={alpha:.3e}"
            )

        grad_h_new = self.ops.compute_gradient(h_new)
        u_new = u_star - dt * self.g * grad_h_new

        return h_new, u_new

    def _helmholtz_richardson(self, rhs, h0, alpha, max_iter=500, tol=1e-8):
        h = np.asarray(h0, dtype=np.float64).copy()
        omega = 0.4

        for i in range(max_iter):
            grad_h = self.ops.compute_gradient(h)
            div_grad = self.ops.compute_divergence(grad_h)
            residual = rhs - (h - alpha * div_grad)
            h_new = h + omega * residual
            res_norm = float(np.linalg.norm(residual))
            h = h_new
            if res_norm < tol:
                break

        return h

    def step_rk3_ffsi(self, dt):
        h0, u0 = self.h.copy(), self.u.copy()
        
        diag0 = self.compute_diagnostics(h0, u0)
        ke0 = np.sum(diag0['ke'] * self.ops.areaCell)
        pe0 = np.sum(diag0['pe'] * self.ops.areaCell)
        energy0 = float(ke0 + pe0)

        b = [1.0 / 3.0, 1.0 / 2.0, 1.0]
        h_stage, u_stage = h0.copy(), u0.copy()

        # ---- RK3 显式慢过程 + 隐式快波 ----
        for stage in range(3):
            dh_s, du_s = self.compute_slow_tendencies(h_stage, u_stage)
            dt_stage = dt * b[stage]
            h_star = h0 + dt_stage * dh_s
            u_star = u0 + dt_stage * du_s
            h_stage, u_stage = self.solve_implicit_fast(h_star, u_star, dt_stage)

        # ---- 后处理前的诊断 ----
        diag_new = self.compute_diagnostics(h_stage, u_stage)
        ke_new = np.sum(diag_new['ke'] * self.ops.areaCell)
        pe_new = np.sum(diag_new['pe'] * self.ops.areaCell)
        energy_new = float(ke_new + pe_new)

        self.h = h_stage
        self.u = u_stage
        self.time += dt
        self.step_count += 1
        return self._check_diagnostics()

    def _check_diagnostics(self):
        diag = self.compute_diagnostics()
        energy = float(np.sum(diag['ke'] * self.ops.areaCell) +
                      np.sum(diag['pe'] * self.ops.areaCell))
        # 总质量（浅水方程中 ∝ ∫(H_bg + h) dA）
        mass = float(np.sum(diag['h_total'] * self.ops.areaCell))
        print(f"[Step {self.step_count:04d}] t={self.time / 3600:7.2f}h | "
          f"Total Energy = {energy:.6e} | Total Mass = {mass:.6e}")
        
        print("max self.h",np.max(diag['h_total']))
        print("min self.h",np.min(diag['h_total']))

        return {'energy': energy, 'mass': mass}

    def check_nan(self):
        if not np.all(np.isfinite(self.h)):
            raise RuntimeError(f"NaN in h at step {self.step_count}")
        if not np.all(np.isfinite(self.u)):
            raise RuntimeError(f"NaN in u at step {self.step_count}")

    def set_gaussian_pulse(self, amplitude=20.0, lon_c=np.pi, lat_c=0.0, width=1.2e6):
        width_rad = width / self.radius
        dlon = self.ops.lonCell - lon_c
        # 关键修正：处理经度周期性
        dlon = (dlon + np.pi) % (2.0 * np.pi) - np.pi
        dlat = self.ops.latCell - lat_c
        dist = np.sqrt((dlon * np.cos(lat_c)) ** 2 + dlat ** 2)
        self.h = (amplitude * np.exp(-(dist / width_rad) ** 2)).astype(np.float64)
        self.u = np.zeros(self.ops.nEdges, dtype=np.float64)
        self.time = 0.0
        self.step_count = 0

    def set_geostrophic_jet(self, u0=10.0):
        lat_c = self.ops.latCell
        h_eq = -(self.radius * self.omega * u0 / self.g) * np.sin(lat_c) ** 2
        self.h = (h_eq - np.mean(h_eq)).astype(np.float64)
        self.u = np.zeros(self.ops.nEdges, dtype=np.float64)
        self.time = 0.0
        self.step_count = 0

    def set_random_noise(self, h_amp=0.5, u_amp=0.05, seed=42):
        np.random.seed(seed)
        self.h = (h_amp * (2.0 * np.random.rand(self.ops.nCells) - 1.0)).astype(np.float64)
        self.u = (u_amp * (2.0 * np.random.rand(self.ops.nEdges) - 1.0)).astype(np.float64)
        self.time = 0.0
        self.step_count = 0
