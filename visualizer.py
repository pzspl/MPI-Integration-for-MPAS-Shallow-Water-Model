import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

# =====================================================================
# 可视化模块（已修复 vertex/cell 长度不匹配问题）
# =====================================================================
class MPASVisualizer:
    def __init__(self, model):
        self.model = model
        self.ops = model.ops
        self._tri = self._build_triangulation()
        self.energy_history = []
        self.time_history = []

    def _build_triangulation(self, center_lon=180.0):
        """构建以 center_lon 为中心的三角剖分"""
        lon = np.degrees(self.ops.lonCell)
        lat = np.degrees(self.ops.latCell)
        
        # 经度循环平移：使 center_lon 位于图面中心
        # 例如 center_lon=180 时，经度范围变为 0~360
        lon = (lon - center_lon + 180.0) % 360.0 + (center_lon - 180.0)
        
        # ... 原有拓扑构建逻辑保持不变 ...
        if hasattr(self.ops, 'cellsOnVertex'):
            try:
                triangs = self.ops.cellsOnVertex.T - 1
                valid = np.all(triangs >= 0, axis=1)
                triangs = triangs[valid]
                return mtri.Triangulation(lon, lat, triangles=triangs)
            except Exception:
                pass
        
        if hasattr(self.ops, 'verticesOnCell') and hasattr(self.ops, 'nEdgesOnCell'):
            try:
                triangles = []
                for i in range(self.ops.nCells):
                    nv = self.ops.nEdgesOnCell[i]
                    verts = self.ops.verticesOnCell[i, :nv] - 1
                    for k in range(nv - 1):
                        triangles.append([i, verts[k], verts[k+1]])
                    triangles.append([i, verts[-1], verts[0]])
                return mtri.Triangulation(lon, lat, triangles=np.array(triangles))
            except Exception:
                pass
        
        return mtri.Triangulation(lon, lat)

    # -----------------------------------------------------------------
    # 核心修复：vertex-based 场 → cell-based 插值
    # -----------------------------------------------------------------
    def _vertex_to_cell(self, v_field):
        """
        将定义在 vertices 上的场（如涡度 zeta）插值到 cell centers。
        利用 verticesOnCell 对每个 cell 周围的 vertex 值取平均。
        """
        if not hasattr(self.ops, 'verticesOnCell') or not hasattr(self.ops, 'nEdgesOnCell'):
            raise RuntimeError(
                "Mesh 缺少 verticesOnCell / nEdgesOnCell，无法进行 vertex→cell 插值"
            )
        c_field = np.zeros(self.ops.nCells, dtype=np.float64)
        for i in range(self.ops.nCells):
            nv = int(self.ops.nEdgesOnCell[i])
            verts = self.ops.verticesOnCell[i, :nv] - 1
            c_field[i] = np.mean(v_field[verts])
        return c_field

    def _edge_to_cell(self, e_field):
        """
        将定义在 edges 上的场插值到 cell centers（简单平均）。
        部分算子可能已提供此功能，这里作为兜底。
        """
        if not hasattr(self.ops, 'edgesOnCell') or not hasattr(self.ops, 'nEdgesOnCell'):
            raise RuntimeError(
                "Mesh 缺少 edgesOnCell / nEdgesOnCell，无法进行 edge→cell 插值"
            )
        c_field = np.zeros(self.ops.nCells, dtype=np.float64)
        for i in range(self.ops.nCells):
            ne = int(self.ops.nEdgesOnCell[i])
            edges = self.ops.edgesOnCell[i, :ne] - 1
            c_field[i] = np.mean(e_field[edges])
        return c_field

    # -----------------------------------------------------------------
    # 1. 网格拓扑
    # -----------------------------------------------------------------
    def plot_mesh_topology(self, ax=None, figsize=(10, 6), 
                           show_cells=True, show_edges=False, 
                           cell_color='steelblue', edge_color='gray',
                           title="MPAS Voronoi Mesh Topology"):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        lon = np.degrees(self.ops.lonCell)
        lat = np.degrees(self.ops.latCell)
        
        if show_cells:
            ax.scatter(lon, lat, s=3, c=cell_color, alpha=0.6, label='Cell Centers')
        
        if show_edges and hasattr(self.ops, 'lonEdge') and hasattr(self.ops, 'latEdge'):
            ax.scatter(np.degrees(self.ops.lonEdge), np.degrees(self.ops.latEdge), 
                      s=1, c='orange', alpha=0.4, label='Edge Centers')
            
        ax.triplot(self._tri, color=edge_color, linewidth=0.3, alpha=0.5)
        
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.set_title(title)
        ax.set_xlim([-180, 180])
        ax.set_ylim([-90, 90])
        ax.grid(True, linestyle='--', alpha=0.3)
        if show_cells or show_edges:
            ax.legend(loc='upper right', fontsize=8)
        fig.tight_layout()
        return fig, ax

    # -----------------------------------------------------------------
    # 2. 标量场（统一要求 cell-based 数据）
    # -----------------------------------------------------------------
    def plot_scalar(self, field, title="Scalar Field", cmap='RdBu_r', 
                    clabel="", levels=50, cbar=True, ax=None, figsize=(10, 6),
                    center_lon=180.0):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        if len(field) != len(self._tri.x):
            raise ValueError(
                f"Field length ({len(field)}) does not match triangulation nodes "
                f"({len(self._tri.x)}). For vertex-based fields, use "
                f"_vertex_to_cell() before plotting."
            )

        tcf = ax.tricontourf(self._tri, field, levels=levels, cmap=cmap, extend='both')
        
        if cbar:
            cbar_obj = fig.colorbar(tcf, ax=ax, shrink=0.6, pad=0.02)
            cbar_obj.set_label(clabel, fontsize=10)
        
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.set_title(title)
        
        # 关键：调整 xlim 使 center_lon 位于中心
        ax.set_xlim([center_lon - 180.0, center_lon + 180.0])
        ax.set_ylim([-90, 90])
        ax.grid(True, linestyle='--', alpha=0.3)
        fig.tight_layout()
        return fig, ax, tcf

    def plot_height(self, h=None, **kwargs):
        if h is None:
            h = self.model.h
        kwargs.setdefault('title', f"Height Perturbation (t={self.model.time/3600:.2f}h)")
        kwargs.setdefault('clabel', "h' (m)")
        kwargs.setdefault('cmap', 'RdBu_r')
        return self.plot_scalar(h, **kwargs)

    def plot_vorticity(self, u=None, **kwargs):
        if u is None:
            u = self.model.u
        zeta_vertex = self.ops.compute_curl(u)
        # 关键修复：将 vertex-based 涡度插值到 cells
        zeta_cell = self._vertex_to_cell(zeta_vertex)
        kwargs.setdefault('title', f"Relative Vorticity (t={self.model.time/3600:.2f}h)")
        kwargs.setdefault('clabel', "ζ (s⁻¹)")
        kwargs.setdefault('cmap', 'PuOr_r')
        return self.plot_scalar(zeta_cell, **kwargs)

    def plot_total_height(self, **kwargs):
        h_total = self.model.H_bg + self.model.h
        kwargs.setdefault('title', f"Total Height (t={self.model.time/3600:.2f}h)")
        kwargs.setdefault('clabel', "H (m)")
        kwargs.setdefault('cmap', 'YlGnBu')
        return self.plot_scalar(h_total, **kwargs)

    # -----------------------------------------------------------------
    # 3. 矢量场（速度）
    # -----------------------------------------------------------------
    def plot_velocity(self, u=None, ax=None, figsize=(10, 6), 
                      skip=5, scale=50, color='k', title=None):
        if u is None:
            u = self.model.u
        
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        lon = np.degrees(self.ops.lonCell)
        lat = np.degrees(self.ops.latCell)
        u_lon, u_lat = self._approximate_cell_velocity(u)
        
        mask = np.arange(len(lon)) % skip == 0
        ax.quiver(lon[mask], lat[mask], u_lon[mask], u_lat[mask],
                  scale=scale, color=color, width=0.003, alpha=0.7)
        
        if title is None:
            title = f"Velocity Field (t={self.model.time/3600:.2f}h)"
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.set_title(title)
        ax.set_xlim([-180, 180])
        ax.set_ylim([-90, 90])
        ax.grid(True, linestyle='--', alpha=0.3)
        fig.tight_layout()
        return fig, ax

    def _approximate_cell_velocity(self, u):
        if not hasattr(self.ops, 'edgesOnCell') or not hasattr(self.ops, 'nEdgesOnCell'):
            return np.zeros(self.ops.nCells), np.zeros(self.ops.nCells)
        
        try:
            u_lon = np.zeros(self.ops.nCells)
            u_lat = np.zeros(self.ops.nCells)
            lon = self.ops.lonCell
            lat = self.ops.latCell
            
            for i in range(self.ops.nCells):
                ne = int(self.ops.nEdgesOnCell[i])
                edges = self.ops.edgesOnCell[i, :ne] - 1
                if hasattr(self.ops, 'angleEdge'):
                    angles = self.ops.angleEdge[edges]
                else:
                    dlon = self.ops.lonEdge[edges] - lon[i]
                    dlat = self.ops.latEdge[edges] - lat[i]
                    angles = np.arctan2(dlat, dlon * np.cos(lat[i]))
                
                u_e = np.mean(u[edges] * np.sin(angles))
                u_n = np.mean(u[edges] * np.cos(angles))
                u_lon[i] = u_e
                u_lat[i] = u_n
            return u_lon, u_lat
        except Exception:
            return np.zeros(self.ops.nCells), np.zeros(self.ops.nCells)

    # -----------------------------------------------------------------
    # 4. 综合诊断面板（2×2 布局）—— 已修复 zeta 插值
    # -----------------------------------------------------------------
    def plot_dashboard(self, h=None, u=None, save_path=None, dpi=150):
        if h is None:
            h = self.model.h
        if u is None:
            u = self.model.u
            
        diag = self.model.compute_diagnostics(h, u)
        # 关键修复：vertex-based 的 zeta 必须转到 cells
        zeta_cell = self._vertex_to_cell(diag['zeta'])
        ke = diag['ke']
        h_total = diag['h_total']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        self.plot_scalar(h_total, title="Total Height H", cmap='YlGnBu', 
                         clabel="H (m)", ax=axes[0,0])
        self.plot_scalar(h, title="Height Perturbation h'", cmap='RdBu_r', 
                         clabel="h' (m)", ax=axes[0,1])
        self.plot_scalar(zeta_cell, title="Relative Vorticity", cmap='PuOr_r', 
                         clabel="ζ (s⁻¹)", ax=axes[1,0])
        self.plot_scalar(ke, title="Kinetic Energy", cmap='plasma', 
                         clabel="KE (J/kg)", ax=axes[1,1])
        
        fig.suptitle(f"MPAS Shallow Water Diagnostics  (t={self.model.time/3600:.2f}h, "
                     f"step={self.model.step_count})", fontsize=14, y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
            plt.close(fig)
        return fig, axes

    # -----------------------------------------------------------------
    # 5. 能量时间序列
    # -----------------------------------------------------------------
    def update_energy_history(self):
        diag = self.model.compute_diagnostics()
        ke = np.sum(diag['ke'] * self.ops.areaCell)
        pe = np.sum(diag['pe'] * self.ops.areaCell)
        self.energy_history.append(float(ke + pe))
        self.time_history.append(self.model.time / 3600.0)

    def plot_energy_series(self, ax=None, figsize=(8, 4), save_path=None, dpi=150):
        if not self.energy_history:
            self.update_energy_history()
            
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
            
        ax.plot(self.time_history, self.energy_history, 'o-', color='darkgreen', 
                markersize=3, linewidth=1.2)
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Total Energy (J)")
        ax.set_title("Energy Conservation Trace")
        ax.grid(True, linestyle='--', alpha=0.4)
        
        if len(self.energy_history) > 1:
            e0 = self.energy_history[0]
            de = np.array(self.energy_history) - e0
            ax_twin = ax.twinx()
            ax_twin.plot(self.time_history, de / e0 * 100, '--', color='crimson', 
                        alpha=0.5, label='Relative drift %')
            ax_twin.set_ylabel("Relative Drift (%)", color='crimson')
            ax_twin.tick_params(axis='y', labelcolor='crimson')
            
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
            plt.close(fig)
        return fig, ax

    # -----------------------------------------------------------------
    # 6. 动画帧导出
    # -----------------------------------------------------------------
    def save_frame(self, prefix="frame", output_dir="./frames"):
        os.makedirs(output_dir, exist_ok=True)
        fname = os.path.join(output_dir, f"{prefix}_{self.model.step_count:04d}.png")
        self.plot_dashboard(save_path=fname)
        self.plot_energy_series(save_path=fname.replace("frame", "energy"))
        return fname
