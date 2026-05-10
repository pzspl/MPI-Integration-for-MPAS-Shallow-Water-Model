"""
MPAS风格球面SCVT网格生成器 - 修复版
修复Numba标量clip问题
"""

import numpy as np
from numba import njit, prange
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ============================================================================
# 1. 球面几何基础工具
# ============================================================================

@njit(cache=True)
def spherical_to_cartesian(lon: float, lat: float, radius: float = 1.0) -> Tuple[float, float, float]:
    """球面坐标转笛卡尔坐标"""
    x = radius * np.cos(lat) * np.cos(lon)
    y = radius * np.cos(lat) * np.sin(lon)
    z = radius * np.sin(lat)
    return x, y, z


@njit(cache=True)
def cartesian_to_spherical(x: float, y: float, z: float) -> Tuple[float, float]:
    """笛卡尔坐标转球面坐标"""
    lon = np.arctan2(y, x)
    lat = np.arctan2(z, np.sqrt(x*x + y*y))
    return lon, lat


@njit(cache=True)
def great_circle_distance(p1: np.ndarray, p2: np.ndarray, radius: float = 1.0) -> float:
    """计算球面上两点间的大圆距离（Haversine公式）"""
    dlon = p2[0] - p1[0]
    dlat = p2[1] - p1[1]
    
    a = np.sin(dlat/2)**2 + np.cos(p1[1]) * np.cos(p2[1]) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return radius * c


@njit(cache=True)
def spherical_centroid(points: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """计算球面质心"""
    n = points.shape[0]
    x_sum, y_sum, z_sum = 0.0, 0.0, 0.0
    
    for i in range(n):
        lon, lat = points[i]
        x = np.cos(lat) * np.cos(lon)
        y = np.cos(lat) * np.sin(lon)
        z = np.sin(lat)
        
        if weights is not None:
            w = weights[i]
            x_sum += x * w
            y_sum += y * w
            z_sum += z * w
        else:
            x_sum += x
            y_sum += y
            z_sum += z
    
    # 归一化到单位球面
    norm = np.sqrt(x_sum**2 + y_sum**2 + z_sum**2)
    x_c, y_c, z_c = x_sum/norm, y_sum/norm, z_sum/norm
    
    lon_c = np.arctan2(y_c, x_c)
    lat_c = np.arctan2(z_c, np.sqrt(x_c**2 + y_c**2))
    
    return np.array([lon_c, lat_c])


def spherical_triangle_area(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, radius: float = 1.0) -> float:
    """
    计算球面三角形面积（L'Huilier定理）
    注意：不使用@njit，因为内部使用标量clip
    """
    # 转换为笛卡尔坐标
    def to_cart(p):
        lon, lat = p
        return np.array([
            np.cos(lat) * np.cos(lon),
            np.cos(lat) * np.sin(lon),
            np.sin(lat)
        ])
    
    a_vec = to_cart(p1)
    b_vec = to_cart(p2)
    c_vec = to_cart(p3)
    
    # 计算边长（角度）- 手动实现clip避免Numba标量问题
    def safe_arccos(val):
        """将值限制在[-1, 1]范围内"""
        if val > 1.0:
            val = 1.0
        elif val < -1.0:
            val = -1.0
        return np.arccos(val)
    
    a = safe_arccos(np.dot(b_vec, c_vec))
    b = safe_arccos(np.dot(a_vec, c_vec))
    c = safe_arccos(np.dot(a_vec, b_vec))
    
    s = (a + b + c) / 2.0
    
    # L'Huilier公式计算球面过剩
    tan_E_4 = np.sqrt(np.tan(s/2) * np.tan((s-a)/2) * 
                      np.tan((s-b)/2) * np.tan((s-c)/2))
    E = 4 * np.arctan(tan_E_4)
    
    return E * radius**2


# ============================================================================
# 2. 空间排序：递归惯性二分 (Recursive Inertial Bisection)
# ============================================================================

def _rib_order(points):
    """
    Recursive Inertial Bisection: order points so that any contiguous block
    forms a spatially compact set. At each recursion level, split along the
    principal axis (direction of maximum variance).

    This produces a binary-space-partition tree ordering. For MPI block
    partitioning with any power-of-two rank count, the splits align naturally
    with the tree, minimizing the partition boundary (ghost layer).

    Parameters
    ----------
    points : ndarray (N, 3)
        3D Cartesian coordinates on the unit sphere.

    Returns
    -------
    perm : ndarray (N,) int
        Permutation that sorts points into RIB order.
    """
    n = len(points)
    perm = np.empty(n, dtype=np.int32)
    indices = np.arange(n, dtype=np.int32)
    _rib_recurse(points, indices, perm, 0, n, 0)
    return perm


def _rib_recurse(points, indices, perm_out, lo, hi, depth):
    """Recursive helper for _rib_order. Mutates perm_out[lo:hi]."""
    size = hi - lo
    if size <= 1:
        if size == 1:
            perm_out[lo] = indices[0]
        return

    idx = indices[:size]
    pts = points[idx]
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    principal = vt[0]  # first principal component
    proj = centered @ principal
    order = np.argsort(proj)
    idx_sorted = idx[order]

    mid = lo + size // 2
    _rib_recurse(points, idx_sorted[:size // 2], perm_out, lo, mid, depth + 1)
    _rib_recurse(points, idx_sorted[size // 2:], perm_out, mid, hi, depth + 1)


# ============================================================================
# 3. Lloyd 松弛算法（核心）
# ============================================================================

class LloydOptimizer:
    """
    Lloyd算法优化器：迭代移动生成点到其Voronoi区域的质心
    """
    
    def __init__(
        self, 
        initial_points: np.ndarray,
        radius: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-6,
        verbose: bool = True
    ):
        self.points = np.asarray(initial_points)
        self.radius = radius
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.history = []
    
    def optimize(self, callback: Optional[callable] = None) -> np.ndarray:
        """执行Lloyd松弛"""
        from scipy.spatial import SphericalVoronoi
        
        for iteration in range(self.max_iter):
            # 计算当前Voronoi图
            cart_points = np.array([
                spherical_to_cartesian(p[0], p[1], self.radius) 
                for p in self.points
            ])
            
            sv = SphericalVoronoi(cart_points, self.radius, [0, 0, 0])
            sv.sort_vertices_of_regions()
            
            # 计算新质心
            new_points = np.zeros_like(self.points)
            for i, region in enumerate(sv.regions):
                if len(region) == 0:
                    new_points[i] = self.points[i]
                    continue
                
                # 获取区域顶点
                verts_cart = sv.vertices[region]
                verts_lonlat = np.array([
                    cartesian_to_spherical(v[0], v[1], v[2]) 
                    for v in verts_cart
                ])
                
                # 计算质心
                new_points[i] = spherical_centroid(verts_lonlat)
            
            # 计算平均位移
            displacements = np.array([
                great_circle_distance(self.points[i], new_points[i], self.radius)
                for i in range(len(self.points))
            ])
            avg_disp = np.mean(displacements)
            max_disp = np.max(displacements)
            
            self.history.append({
                'iter': iteration,
                'avg_disp': avg_disp,
                'max_disp': max_disp
            })
            
            if self.verbose and iteration % 10 == 0:
                print(f"Iter {iteration}: avg_disp={avg_disp:.2e}, max_disp={max_disp:.2e}")
            
            if callback:
                callback(iteration, self.points, avg_disp)
            
            self.points = new_points
            
            # 检查收敛
            if avg_disp < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration}")
                break
        
        return self.points
    
    def plot_convergence(self, ax=None):
        """绘制收敛历史"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        
        iters = [h['iter'] for h in self.history]
        avg_disps = [h['avg_disp'] for h in self.history]
        max_disps = [h['max_disp'] for h in self.history]
        
        ax.semilogy(iters, avg_disps, 'b-', label='Average displacement')
        ax.semilogy(iters, max_disps, 'r--', label='Max displacement')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Displacement')
        ax.set_title('Lloyd Optimization Convergence')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return ax


# ============================================================================
# 4. MPAS 风格网格生成器（高级封装）
# ============================================================================

class MPASSphericalMesh:
    """
    MPAS风格球面非结构网格生成器
    生成符合MPAS拓扑规范的网格：cells, edges, vertices关系
    """
    
    def __init__(self, n_cells: int, radius: float = 1.0, seed: int = 42):
        self.n_cells_target = n_cells
        self.radius = radius
        self.seed = seed
        
        # 网格拓扑数据结构（MPAS风格）
        self.nCells = 0
        self.nEdges = 0
        self.nVertices = 0
        
        # 坐标
        self.lonCell = None
        self.latCell = None
        self.lonEdge = None
        self.latEdge = None
        self.lonVertex = None
        self.latVertex = None
        
        # 拓扑关系
        self.cellsOnEdge = None
        self.edgesOnCell = None
        self.verticesOnCell = None
        self.cellsOnVertex = None
        self.nEdgesOnCell = None
        self.nCellsOnVertex = None
        self.verticesOnEdge = None 
        
        # 几何属性
        self.areaCell = None
        self.dvEdge = None
        self.dcEdge = None
        self.angleEdge = None
    
    def generate(self, lloyd_iter: int = 500, lloyd_tol: float = 1e-8) -> None:
        """生成完整网格"""
        # 1. 初始化生成点（Fibonacci球面均匀分布）
        np.random.seed(self.seed)
        self.lonCell, self.latCell = self._fibonacci_sphere(self.n_cells_target)
        self.nCells = len(self.lonCell)
        
        print(f"Initializing {self.nCells} generators...")
        
        # 2. Lloyd松弛优化
        optimizer = LloydOptimizer(
            np.column_stack([self.lonCell, self.latCell]),
            radius=self.radius,
            max_iter=lloyd_iter,
            tol=lloyd_tol,
            verbose=True
        )
        optimized = optimizer.optimize()
        self.lonCell, self.latCell = optimized[:, 0], optimized[:, 1]
        
        # 3. 构建Voronoi图和拓扑
        self._build_topology()
        
        # 4. 计算几何量
        self._compute_geometry()

        # 5. 递归惯性二分空间排序（使连续索引对应空间紧致子域）
        self._spatial_reorder()

        print(f"\nMesh generation complete:")
        print(f"  Cells: {self.nCells}")
        print(f"  Edges: {self.nEdges}")
        print(f"  Vertices: {self.nVertices}")
        print(f"  Resolution: ~{np.mean(self.dvEdge)/1e3:.1f} km")
    
    def _fibonacci_sphere(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Fibonacci球面采样"""
        indices = np.arange(0, n, dtype=float) + 0.5
        phi = np.arccos(1 - 2*indices/n)
        theta = np.pi * (1 + np.sqrt(5)) * indices
        
        lat = np.pi/2 - phi
        lon = theta % (2*np.pi)
        
        return lon, lat
    
    def _build_topology(self) -> None:
        """构建MPAS风格的网格拓扑关系"""
        from scipy.spatial import SphericalVoronoi
        
        # 转换到笛卡尔坐标
        cart_cells = np.array([
            spherical_to_cartesian(self.lonCell[i], self.latCell[i], self.radius)
            for i in range(self.nCells)
        ])
        
        # 计算Voronoi图
        sv = SphericalVoronoi(cart_cells, self.radius, [0, 0, 0])
        sv.sort_vertices_of_regions()
        
        # Voronoi顶点即为MPAS的网格单元顶点
        self.nVertices = len(sv.vertices)
        self.lonVertex = np.zeros(self.nVertices)
        self.latVertex = np.zeros(self.nVertices)
        for i in range(self.nVertices):
            v = sv.vertices[i]
            self.lonVertex[i], self.latVertex[i] = cartesian_to_spherical(
                v[0], v[1], v[2]
            )
        
        # 构建边和拓扑关系
        edge_map = {}
        cells_on_edge = []
        edge_vertices = []
        
        for region_idx, region in enumerate(sv.regions):
            n_vert = len(region)
            for j in range(n_vert):
                v_curr = region[j]
                v_next = region[(j+1) % n_vert]
                edge_key = tuple(sorted([v_curr, v_next]))
                
                if edge_key not in edge_map:
                    edge_map[edge_key] = len(cells_on_edge)
                    edge_vertices.append([v_curr, v_next])
                    cells_on_edge.append([region_idx, -1])
                else:
                    edge_idx = edge_map[edge_key]
                    cells_on_edge[edge_idx][1] = region_idx
        
        self.nEdges = len(edge_map)
        self.cellsOnEdge = np.array(cells_on_edge)
        self.verticesOnEdge = np.array(edge_vertices) 
        
        # 计算边中点坐标
        self.lonEdge = np.zeros(self.nEdges)
        self.latEdge = np.zeros(self.nEdges)
        for i in range(self.nEdges):
            v1, v2 = edge_vertices[i]
            p1 = np.array([self.lonVertex[v1], self.latVertex[v1]])
            p2 = np.array([self.lonVertex[v2], self.latVertex[v2]])
            # 边中点（球面中点）
            mid_cart = (sv.vertices[v1] + sv.vertices[v2]) / 2.0
            mid_cart = mid_cart / np.linalg.norm(mid_cart) * self.radius
            self.lonEdge[i], self.latEdge[i] = cartesian_to_spherical(
                mid_cart[0], mid_cart[1], mid_cart[2]
            )
        
        # 构建 edgesOnCell 和 verticesOnCell
        max_edges = max(len(r) for r in sv.regions)
        self.edgesOnCell = np.full((self.nCells, max_edges), -1, dtype=int)
        self.verticesOnCell = np.full((self.nCells, max_edges), -1, dtype=int)
        self.nEdgesOnCell = np.zeros(self.nCells, dtype=int)
        
        for region_idx, region in enumerate(sv.regions):
            n_vert = len(region)
            self.nEdgesOnCell[region_idx] = n_vert
            for j in range(n_vert):
                v_curr = region[j]
                v_next = region[(j+1) % n_vert]
                edge_key = tuple(sorted([v_curr, v_next]))
                edge_idx = edge_map[edge_key]
                
                self.edgesOnCell[region_idx, j] = edge_idx
                self.verticesOnCell[region_idx, j] = v_curr
        
        # 构建 cellsOnVertex
        vertex_cells = [[] for _ in range(self.nVertices)]
        for cell_idx, region in enumerate(sv.regions):
            for v in region:
                vertex_cells[v].append(cell_idx)
        
        max_cell_on_vertex = max(len(vc) for vc in vertex_cells)
        self.cellsOnVertex = np.full((self.nVertices, max_cell_on_vertex), -1, dtype=int)
        self.nCellsOnVertex = np.zeros(self.nVertices, dtype=int)
        
        for v_idx, cells in enumerate(vertex_cells):
            self.nCellsOnVertex[v_idx] = len(cells)
            for i, c in enumerate(cells):
                self.cellsOnVertex[v_idx, i] = c
    
    def _compute_geometry(self) -> None:
        """计算网格几何量"""
        # 单元面积
        self.areaCell = np.zeros(self.nCells)
        for i in range(self.nCells):
            verts = self.verticesOnCell[i, :self.nEdgesOnCell[i]]
            if len(verts) < 3:
                continue
            
            center = np.array([self.lonCell[i], self.latCell[i]])
            area = 0.0
            v_coords = np.array([
                [self.lonVertex[v], self.latVertex[v]] for v in verts
            ])
            
            for j in range(len(verts)):
                v1 = v_coords[j]
                v2 = v_coords[(j+1) % len(verts)]
                area += spherical_triangle_area(center, v1, v2, self.radius)
            
            self.areaCell[i] = area
        
        # 边长度（大圆距离）
        self.dvEdge = np.zeros(self.nEdges)
        for i in range(self.nEdges):
            c1, c2 = self.cellsOnEdge[i]
            if c2 == -1:
                self.dvEdge[i] = 0.0
            else:                
                p1 = np.array([self.lonCell[c1], self.latCell[c1]])
                p2 = np.array([self.lonCell[c2], self.latCell[c2]])
                self.dvEdge[i] = great_circle_distance(p1, p2, self.radius)
        
        # 单元中心间距
        self.dcEdge = self.dvEdge.copy()
        
        # 边方向角
        self.angleEdge = np.zeros(self.nEdges)
        for i in range(self.nEdges):
            c1, c2 = self.cellsOnEdge[i]
            if c2 != -1:
                dlon = self.lonCell[c2] - self.lonCell[c1]
                self.angleEdge[i] = np.arctan2(
                    np.sin(dlon) * np.cos(self.latCell[c2]),
                    np.cos(self.latCell[c1]) * np.sin(self.latCell[c2]) -
                    np.sin(self.latCell[c1]) * np.cos(self.latCell[c2]) * np.cos(dlon)
                )

    def _spatial_reorder(self) -> None:
        """
        Reorder mesh entities for spatial locality.

        Cells are ordered by Recursive Inertial Bisection (RIB): recursively
        split along the principal axis of maximum variance. This produces a
        binary-space-partition tree where any contiguous block of indices is
        spatially compact — critical for MPI block partitioning.

        Edges and vertices are then sorted by their minimum adjacent cell
        index, grouping them with their primary cell cluster.
        """
        # ---- Cell ordering: Recursive Inertial Bisection ----
        xc = np.cos(self.latCell) * np.cos(self.lonCell)
        yc = np.cos(self.latCell) * np.sin(self.lonCell)
        zc = np.sin(self.latCell)
        pts = np.column_stack([xc, yc, zc])

        cell_perm = _rib_order(pts)
        cell_inv = np.empty(self.nCells, dtype=np.int32)
        for i in range(self.nCells):
            cell_inv[cell_perm[i]] = i

        # ---- Remap cell refs in edge/vertex topology (old -> new) ----
        mask = self.cellsOnEdge != -1
        self.cellsOnEdge[mask] = cell_inv[self.cellsOnEdge[mask]]

        mask = self.cellsOnVertex != -1
        self.cellsOnVertex[mask] = cell_inv[self.cellsOnVertex[mask]]

        # ---- Reorder cell arrays ----
        self.lonCell = self.lonCell[cell_perm]
        self.latCell = self.latCell[cell_perm]
        self.areaCell = self.areaCell[cell_perm]
        self.nEdgesOnCell = self.nEdgesOnCell[cell_perm]
        self.edgesOnCell = self.edgesOnCell[cell_perm]
        self.verticesOnCell = self.verticesOnCell[cell_perm]

        # ---- Edge ordering: group by minimum adjacent cell index ----
        # After cell reordering, sort edges so edges of nearby cells are together
        edge_key = np.full(self.nEdges, self.nCells, dtype=np.int32)
        for e in range(self.nEdges):
            c0, c1 = self.cellsOnEdge[e, 0], self.cellsOnEdge[e, 1]
            valid = [c for c in (c0, c1) if c != -1]
            if valid:
                edge_key[e] = min(valid)

        edge_perm = np.argsort(edge_key)
        edge_inv = np.empty(self.nEdges, dtype=np.int32)
        for i in range(self.nEdges):
            edge_inv[edge_perm[i]] = i

        # ---- Remap edge refs in cell topology ----
        mask = self.edgesOnCell != -1
        self.edgesOnCell[mask] = edge_inv[self.edgesOnCell[mask]]

        # ---- Reorder edge arrays ----
        self.lonEdge = self.lonEdge[edge_perm]
        self.latEdge = self.latEdge[edge_perm]
        self.dvEdge = self.dvEdge[edge_perm]
        self.dcEdge = self.dcEdge[edge_perm]
        self.angleEdge = self.angleEdge[edge_perm]
        self.cellsOnEdge = self.cellsOnEdge[edge_perm]
        self.verticesOnEdge = self.verticesOnEdge[edge_perm]

        # ---- Vertex ordering: group by minimum adjacent cell index ----
        vert_key = np.full(self.nVertices, self.nCells, dtype=np.int32)
        for v in range(self.nVertices):
            for j in range(self.cellsOnVertex.shape[1]):
                c = self.cellsOnVertex[v, j]
                if c != -1 and c < vert_key[v]:
                    vert_key[v] = c

        vert_perm = np.argsort(vert_key)
        vert_inv = np.empty(self.nVertices, dtype=np.int32)
        for i in range(self.nVertices):
            vert_inv[vert_perm[i]] = i

        # ---- Remap vertex refs in cell/edge topology ----
        mask = self.verticesOnCell != -1
        self.verticesOnCell[mask] = vert_inv[self.verticesOnCell[mask]]

        mask = self.verticesOnEdge != -1
        self.verticesOnEdge[mask] = vert_inv[self.verticesOnEdge[mask]]

        # ---- Reorder vertex arrays ----
        self.lonVertex = self.lonVertex[vert_perm]
        self.latVertex = self.latVertex[vert_perm]
        self.cellsOnVertex = self.cellsOnVertex[vert_perm]

        if hasattr(self, 'nCellsOnVertex') and self.nCellsOnVertex is not None:
            self.nCellsOnVertex = self.nCellsOnVertex[vert_perm]

    def to_netcdf(self, filename: str) -> None:
        """导出为NetCDF格式（兼容MPAS网格格式）"""
        try:
            import netCDF4 as nc
        except ImportError:
            print("NetCDF4 not available, use: pip install netCDF4")
            return
        
        with nc.Dataset(filename, 'w', format='NETCDF4') as ds:
            # 维度
            ds.createDimension('nCells', self.nCells)
            ds.createDimension('nEdges', self.nEdges)
            ds.createDimension('nVertices', self.nVertices)
            max_edges = self.edgesOnCell.shape[1]
            max_cells_on_vertex = self.cellsOnVertex.shape[1]
            ds.createDimension('maxEdges', max_edges)
            ds.createDimension('maxCellsOnVertex', max_cells_on_vertex)
            ds.createDimension('TWO', 2)
            
            # 坐标变量
            lon_cell = ds.createVariable('lonCell', 'f8', ('nCells',))
            lat_cell = ds.createVariable('latCell', 'f8', ('nCells',))
            lon_edge = ds.createVariable('lonEdge', 'f8', ('nEdges',))
            lat_edge = ds.createVariable('latEdge', 'f8', ('nEdges',))
            lon_vertex = ds.createVariable('lonVertex', 'f8', ('nVertices',))
            lat_vertex = ds.createVariable('latVertex', 'f8', ('nVertices',))
            
            lon_cell[:] = self.lonCell
            lat_cell[:] = self.latCell
            lon_edge[:] = self.lonEdge
            lat_edge[:] = self.latEdge
            lon_vertex[:] = self.lonVertex
            lat_vertex[:] = self.latVertex
            
            # 拓扑变量
            cells_on_edge = ds.createVariable('cellsOnEdge', 'i4', ('nEdges', 'TWO'))
            edges_on_cell = ds.createVariable('edgesOnCell', 'i4', ('nCells', 'maxEdges'))
            vertices_on_cell = ds.createVariable('verticesOnCell', 'i4', ('nCells', 'maxEdges'))
            cells_on_vertex = ds.createVariable('cellsOnVertex', 'i4', ('nVertices', 'maxCellsOnVertex'))
            n_edges_on_cell = ds.createVariable('nEdgesOnCell', 'i4', ('nCells',))
            vertices_on_edge = ds.createVariable('verticesOnEdge', 'i4', ('nEdges', 'TWO'))
            
            
            cells_on_edge[:] = self.cellsOnEdge
            edges_on_cell[:] = self.edgesOnCell
            vertices_on_cell[:] = self.verticesOnCell
            cells_on_vertex[:] = self.cellsOnVertex
            n_edges_on_cell[:] = self.nEdgesOnCell
            vertices_on_edge[:] = self.verticesOnEdge 
            
            # 几何变量
            area_cell = ds.createVariable('areaCell', 'f8', ('nCells',))
            dv_edge = ds.createVariable('dvEdge', 'f8', ('nEdges',))
            dc_edge = ds.createVariable('dcEdge', 'f8', ('nEdges',))
            
            area_cell[:] = self.areaCell
            dv_edge[:] = self.dvEdge
            dc_edge[:] = self.dcEdge
            
            # 属性
            ds.on_a_sphere = 'YES'
            ds.sphere_radius = self.radius
        
        print(f"Saved to {filename}")
    
    
# ============================================================================
# 5. 使用示例
# ============================================================================

def main():
    """主函数：生成MPAS风格球面网格并验证"""
    
    # 生成中等分辨率网格（约2562个单元）
    mesh = MPASSphericalMesh(n_cells=30000, radius=6371229.0)
    
    # 生成网格（100次迭代用于测试）
    mesh.generate(lloyd_iter=200, lloyd_tol=1e-10)

    # 2. 保存为 NetCDF 文件（MPAS 标准格式）
    mesh.to_netcdf("./mesh_2562.nc")
    
    return mesh


if __name__ == "__main__":
    mesh = main()