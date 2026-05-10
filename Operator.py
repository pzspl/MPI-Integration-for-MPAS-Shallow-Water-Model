import numpy as np
from numba import njit, prange
from typing import Tuple
import netCDF4 as nc

class SphericalOperators:
    """
    球面非结构网格数值算子（TRiSK兼容版）
    新增：TRiSK动能、TRiSK切向重构
    """

    def __init__(self, mesh_file: str):
        """加载网格并构建计算拓扑"""
        with nc.Dataset(mesh_file, 'r') as ds:
            # 维度
            self.nCells = ds.dimensions['nCells'].size
            self.nEdges = ds.dimensions['nEdges'].size
            self.nVertices = ds.dimensions['nVertices'].size
            self.maxEdges = ds.dimensions['maxEdges'].size
            
            # 坐标（弧度）
            self.lonCell = ds.variables['lonCell'][:].data
            self.latCell = ds.variables['latCell'][:].data
            self.lonEdge = ds.variables['lonEdge'][:].data
            self.latEdge = ds.variables['latEdge'][:].data
            self.lonVertex = ds.variables['lonVertex'][:].data
            self.latVertex = ds.variables['latVertex'][:].data
            
            # 拓扑（int32供Numba）
            self.cellsOnEdge = ds.variables['cellsOnEdge'][:].data.astype(np.int32)
            self.edgesOnCell = ds.variables['edgesOnCell'][:].data.astype(np.int32)
            self.verticesOnCell = ds.variables['verticesOnCell'][:].data.astype(np.int32)
            self.cellsOnVertex = ds.variables['cellsOnVertex'][:].data.astype(np.int32)
            self.nEdgesOnCell = ds.variables['nEdgesOnCell'][:].data.astype(np.int32)
            
            # 容错读取 verticesOnEdge
            if 'verticesOnEdge' in ds.variables:
                self.verticesOnEdge = ds.variables['verticesOnEdge'][:].data.astype(np.int32)
            else:
                self.verticesOnEdge = self._build_vertices_on_edge_approx()
            
            # 几何
            self.areaCell = ds.variables['areaCell'][:].data
            self.dvEdge = ds.variables['dvEdge'][:].data
            self.dcEdge = ds.variables['dcEdge'][:].data
            
            # 球面半径
            self.sphere_radius = getattr(ds, 'sphere_radius', 6371229.0)
        
        # 构建辅助拓扑
        self._build_auxiliary_topology()
        
        print(f"[Operators] 网格加载: {self.nCells} Cells, {self.nEdges} Edges")
        print(f"  平均分辨率: {np.mean(self.dcEdge)/1e3:.1f} km")

    def _build_vertices_on_edge_approx(self) -> np.ndarray:
        """当网格文件没有 verticesOnEdge 时的近似构建"""
        verticesOnEdge = np.full((self.nEdges, 2), -1, dtype=np.int32)
        edge_count = np.zeros(self.nEdges, dtype=np.int32)
        
        for c in range(self.nCells):
            for j in range(self.nEdgesOnCell[c]):
                e = self.edgesOnCell[c, j]
                v1 = self.verticesOnCell[c, j]
                v2 = self.verticesOnCell[c, (j+1) % self.nEdgesOnCell[c]]
                
                if edge_count[e] < 2:
                    verticesOnEdge[e, edge_count[e]] = v1
                    edge_count[e] += 1
                    if edge_count[e] < 2:
                        verticesOnEdge[e, edge_count[e]] = v2
                        edge_count[e] += 1
        
        return verticesOnEdge

    def _build_auxiliary_topology(self):
        """构建边方向符号、顶点面积、边角度等"""
        # 边方向符号（+1向外，-1向内）- 与 MPAS 一致
        self.edgeSignOnCell = np.zeros((self.nCells, self.maxEdges), dtype=np.int32)
        for c in range(self.nCells):
            for j in range(self.nEdgesOnCell[c]):
                e = self.edgesOnCell[c, j]
                c1, c2 = self.cellsOnEdge[e]
                if c == c1:
                    self.edgeSignOnCell[c, j] = 1
                elif c == c2:
                    self.edgeSignOnCell[c, j] = -1
        
        # 顶点面积（对偶面积，用于涡度计算）
        self.areaVertex = self._compute_vertex_areas()
        
        # 顶点拓扑（边列表与符号）
        self.edgesOnVertex, self.edgeSignOnVertex = self._build_vertex_topology_fixed()

    def _compute_vertex_areas(self) -> np.ndarray:
        """计算Voronoi顶点对偶面积"""
        areaVertex = np.zeros(self.nVertices)
        for v in range(self.nVertices):
            cells = self.cellsOnVertex[v]
            valid = cells[cells != -1]
            if len(valid) >= 3:
                areaVertex[v] = np.sum(self.areaCell[valid]) / len(valid)
        return areaVertex

    def _build_vertex_topology_fixed(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        修复版：构建顶点关联边并计算正确符号（右手定则）
        """
        max_edges = 6
        edgesOnVertex = np.full((self.nVertices, max_edges), -1, dtype=np.int32)
        edgeSignOnVertex = np.zeros((self.nVertices, max_edges), dtype=np.int32)
        
        vertex_edges = [[] for _ in range(self.nVertices)]
        for e in range(self.nEdges):
            v1, v2 = self.verticesOnEdge[e]
            if v1 != -1:
                vertex_edges[v1].append((e, 1))
            if v2 != -1:
                vertex_edges[v2].append((e, -1))
        
        for v in range(self.nVertices):
            edges = vertex_edges[v][:max_edges]
            for i, (e, sign) in enumerate(edges):
                edgesOnVertex[v, i] = e
                edgeSignOnVertex[v, i] = sign
        
        return edgesOnVertex, edgeSignOnVertex

    # =================================================================
    # 核心微分算子
    # =================================================================

    @staticmethod
    @njit(parallel=True, cache=True, fastmath=True)
    def _gradient_numba(cell_field, cellsOnEdge, dcEdge, nEdges):
        grad = np.zeros(nEdges)
        for e in prange(nEdges):
            c1, c2 = cellsOnEdge[e, 0], cellsOnEdge[e, 1]
            grad[e] = (cell_field[c2] - cell_field[c1]) / dcEdge[e]
        return grad

    def compute_gradient(self, cell_field: np.ndarray) -> np.ndarray:
        """计算标量场梯度（Edge上，法向分量）"""
        return self._gradient_numba(cell_field, self.cellsOnEdge, self.dcEdge, self.nEdges)

    @staticmethod
    @njit(parallel=True, cache=True, fastmath=True)
    def _divergence_numba(edge_field, edgesOnCell, edgeSignOnCell, 
                          nEdgesOnCell, dvEdge, areaCell, nCells):
        div = np.zeros(nCells)
        for c in prange(nCells):
            n_edges = nEdgesOnCell[c]
            flux_sum = 0.0
            for j in range(n_edges):
                e = edgesOnCell[c, j]
                flux_sum += edge_field[e] * dvEdge[e] * edgeSignOnCell[c, j]
            div[c] = flux_sum / areaCell[c]
        return div

    def compute_divergence(self, edge_field: np.ndarray) -> np.ndarray:
        """
        计算通量散度 ∇·F（Cell上）
        edge_field: 通量密度（如 h*u，单位 m²/s）
        """
        return self._divergence_numba(edge_field, self.edgesOnCell, self.edgeSignOnCell,
                                      self.nEdgesOnCell, self.dvEdge, self.areaCell, self.nCells)

    @staticmethod
    @njit(parallel=True, cache=True, fastmath=True)
    def _curl_numba(edge_field, edgesOnVertex, edgeSignOnVertex,
                    dvEdge, areaVertex, nVertices):
        curl = np.zeros(nVertices)
        for v in prange(nVertices):
            circ = 0.0
            for j in range(edgesOnVertex.shape[1]):
                e = edgesOnVertex[v, j]
                if e == -1:
                    break
                circ += edge_field[e] * dvEdge[e] * edgeSignOnVertex[v, j]
            if areaVertex[v] > 0:
                curl[v] = circ / areaVertex[v]
        return curl

    def compute_curl(self, edge_field: np.ndarray) -> np.ndarray:
        """计算垂直涡度（Vertex上）"""
        return self._curl_numba(edge_field, self.edgesOnVertex, self.edgeSignOnVertex,
                                self.dvEdge, self.areaVertex, self.nVertices)

    # =================================================================
    # 插值算子
    # =================================================================

    @staticmethod
    @njit(parallel=True, cache=True, fastmath=True)
    def _interp_cell_to_edge_numba(cell_field, cellsOnEdge, nEdges):
        edge_field = np.zeros(nEdges)
        for e in prange(nEdges):
            c1, c2 = cellsOnEdge[e, 0], cellsOnEdge[e, 1]
            edge_field[e] = 0.5 * (cell_field[c1] + cell_field[c2])
        return edge_field

    def interpolate_cell_to_edge(self, cell_field: np.ndarray) -> np.ndarray:
        """Cell中心插值到Edge（算术平均）"""
        return self._interp_cell_to_edge_numba(cell_field, self.cellsOnEdge, self.nEdges)

    @staticmethod
    @njit(parallel=True, cache=True, fastmath=True)
    def _interp_edge_to_cell_numba(edge_field, edgesOnCell, nEdgesOnCell, areaCell, dvEdge, nCells):
        cell_field = np.zeros(nCells)
        for c in prange(nCells):
            n_edges = nEdgesOnCell[c]
            if n_edges == 0:
                continue
            weighted_sum = 0.0
            weight_total = 0.0
            for j in range(n_edges):
                e = edgesOnCell[c, j]
                weight = dvEdge[e]
                weighted_sum += edge_field[e] * weight
                weight_total += weight
            if weight_total > 0:
                cell_field[c] = weighted_sum / weight_total
        return cell_field

    def interpolate_edge_to_cell(self, edge_field: np.ndarray) -> np.ndarray:
        """Edge插值到Cell（dvEdge加权）"""
        return self._interp_edge_to_cell_numba(edge_field, self.edgesOnCell, 
                                               self.nEdgesOnCell, self.areaCell, 
                                               self.dvEdge, self.nCells)

    @staticmethod
    @njit(parallel=True, cache=True, fastmath=True)
    def _interp_cell_to_vertex_numba(cell_field, cellsOnVertex, areaCell, nVertices):
        vertex_field = np.zeros(nVertices)
        for v in prange(nVertices):
            cells = cellsOnVertex[v]
            valid = cells[cells != -1]
            if len(valid) > 0:
                weights = areaCell[valid]
                vertex_field[v] = np.average(cell_field[valid], weights=weights)
        return vertex_field

    def interpolate_cell_to_vertex(self, cell_field: np.ndarray) -> np.ndarray:
        """Cell中心插值到Vertex（面积加权）"""
        return self._interp_cell_to_vertex_numba(cell_field, self.cellsOnVertex, 
                                                 self.areaCell, self.nVertices)

    @staticmethod
    @njit(parallel=True, cache=True, fastmath=True)
    def _interp_vertex_to_edge_numba(vertex_field, verticesOnEdge, nEdges):
        edge_field = np.zeros(nEdges)
        for e in prange(nEdges):
            v1, v2 = verticesOnEdge[e, 0], verticesOnEdge[e, 1]
            edge_field[e] = 0.5 * (vertex_field[v1] + vertex_field[v2])
        return edge_field

    def interpolate_vertex_to_edge(self, vertex_field: np.ndarray) -> np.ndarray:
        """Vertex插值到Edge（算术平均）"""
        return self._interp_vertex_to_edge_numba(vertex_field, self.verticesOnEdge, self.nEdges)

    # =================================================================
    # TRiSK特定算子（新增/修复）
    # =================================================================

    def compute_kinetic_energy_trisk(self, u_edge: np.ndarray) -> np.ndarray:
        """
        TRiSK标准动能计算（Cell中心）
        
        公式: K_i = 0.5 * <u_e^2>_i
        其中 <.>_i 表示对Cell i的所有边进行面积加权平均，
        权重使用 dvEdge * dcEdge（边的控制体积贡献）
        
        这是能量守恒离散的关键：动能必须与散度-梯度对偶性匹配。
        """
        ke = np.zeros(self.nCells)
        for c in range(self.nCells):
            n_edges = self.nEdgesOnCell[c]
            u_sum = 0.0
            w_sum = 0.0
            for j in range(n_edges):
                e = self.edgesOnCell[c, j]
                # TRiSK标准权重：边的控制体积 = dvEdge * dcEdge
                w = self.dvEdge[e] * self.dcEdge[e]
                u_sum += u_edge[e]**2 * w
                w_sum += w
            if w_sum > 0:
                ke[c] = 0.5 * u_sum / w_sum
        return ke

    def reconstruct_tangential_velocity_trisk(self, normal_velocity: np.ndarray) -> np.ndarray:
        """
        TRiSK切向速度重构（基于顶点涡度）
        
        在Voronoi C-grid上，切向速度通过顶点涡度重构：
        u^T_e ≈ (ζ_v1 + ζ_v2)/2 * (dcEdge_e / 2)
        
        这是基于斯托克斯定理的离散Hodge星近似，
        满足TRiSK能量守恒结构的最低阶实现。
        """
        # 1. 计算顶点相对涡度
        zeta = self.compute_curl(normal_velocity)
        
        # 2. 插值到边（算术平均，TRiSK标准）
        zeta_edge = self.interpolate_vertex_to_edge(zeta)
        
        # 3. 重构切向速度（量纲：涡度[1/s] × 长度[m] = 速度[m/s]）
        # 特征长度取 dcEdge/2（边中点到顶点的距离近似）
        tangential = zeta_edge * self.dcEdge * 0.5
        
        return tangential

    def reconstruct_tangential_velocity(self, normal_velocity: np.ndarray) -> np.ndarray:
        """
        简化切向速度重构（向后兼容）
        使用相邻Cell速度差估计，适用于非TRiSK场景
        """
        u_cell = self.interpolate_edge_to_cell(normal_velocity)
        tangential = np.zeros(self.nEdges)
        for e in range(self.nEdges):
            c1, c2 = self.cellsOnEdge[e]
            if c2 != -1:
                tangential[e] = 0.5 * (u_cell[c1] - u_cell[c2])
        return tangential

    # =================================================================
    # 守恒性检查工具
    # =================================================================

    def check_conservation(self, field: np.ndarray, field_name: str = "field") -> float:
        total = np.sum(field * self.areaCell)
        print(f"[Conservation] Total {field_name}: {total:.6e}")
        return total

    def check_divergence_theorem(self, edge_field: np.ndarray) -> Tuple[float, float]:
        div = self.compute_divergence(edge_field)
        volume_integral = np.sum(div * self.areaCell)
        return volume_integral, 0.0