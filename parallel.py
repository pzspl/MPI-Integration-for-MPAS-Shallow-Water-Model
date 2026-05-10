"""
MPI Domain Decomposition and Halo Exchange for MPAS Spherical Mesh.

Key design: Numba JIT kernels stay unchanged. Halo exchange fills ghost values
before each operator call. Local topology arrays use remapped indices where
owned elements occupy [0, nOwned) and ghosts occupy [nOwned, nOwned+nGhost).
"""
import numpy as np
from mpi4py import MPI
from numba import njit, prange
from typing import Tuple, Dict, List

# Reuse the static Numba kernels from SphericalOperators
from Operator import SphericalOperators


class DomainDecomposition:
    """Builds MPI partition, ghost layer, local topology, and exchange schedules."""

    def __init__(self, ops: SphericalOperators, comm=None):
        self.comm = comm or MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.nprocs = self.comm.Get_size()
        self.radius = ops.sphere_radius
        self.ops_global = ops  # keep reference to global mesh

        # ---------- 1. Cell partition (block) ----------
        self._partition_cells(ops)

        # ---------- 2. Edge ownership ----------
        self._assign_edges(ops)

        # ---------- 3. Vertex ownership ----------
        self._assign_vertices(ops)

        # ---------- 4. Identify ghost elements ----------
        self._identify_ghosts(ops)

        # ---------- 5. Build local index maps ----------
        self._build_local_maps()

        # ---------- 6. Build local topology (remapped indices) ----------
        self._build_local_topology(ops)

        # ---------- 7. Build exchange schedules ----------
        self._build_exchange_maps()

        # ---------- 8. Recompute auxiliary arrays on local mesh ----------
        self._build_local_auxiliary()

        # ---------- 9. Summary ----------
        self._print_summary()

    # ===================================================================
    # Step 1: Cell partition
    # ===================================================================
    def _partition_cells(self, ops):
        nCells = ops.nCells
        self.cell_starts = np.zeros(self.nprocs, dtype=np.int32)
        self.cell_ends = np.zeros(self.nprocs, dtype=np.int32)
        for r in range(self.nprocs):
            base = nCells // self.nprocs
            rem = nCells % self.nprocs
            self.cell_starts[r] = r * base + min(r, rem)
            self.cell_ends[r] = self.cell_starts[r] + base + (1 if r < rem else 0)

        self.nCellsOwned = int(self.cell_ends[self.rank] - self.cell_starts[self.rank])
        self.ownedCells = np.arange(self.cell_starts[self.rank],
                                    self.cell_ends[self.rank], dtype=np.int32)

        # Fast owner lookup: cell_owner[global_idx] = rank
        self.cell_owner = np.full(ops.nCells, -1, dtype=np.int32)
        for r in range(self.nprocs):
            self.cell_owner[self.cell_starts[r]:self.cell_ends[r]] = r

    # ===================================================================
    # Step 2: Edge ownership
    # ===================================================================
    def _assign_edges(self, ops):
        """
        Edge e is owned by the rank that owns cellsOnEdge[e, 0].
        If cellsOnEdge[e, 0] == -1, fall back to cellsOnEdge[e, 1].
        """
        nEdges = ops.nEdges
        self.edge_owner = np.full(nEdges, -1, dtype=np.int32)
        cellsOnEdge = ops.cellsOnEdge
        for e in range(nEdges):
            c0, c1 = cellsOnEdge[e, 0], cellsOnEdge[e, 1]
            if c0 != -1:
                self.edge_owner[e] = self.cell_owner[c0]
            elif c1 != -1:
                self.edge_owner[e] = self.cell_owner[c1]

        self.ownedEdges = np.where(self.edge_owner == self.rank)[0].astype(np.int32)
        self.nEdgesOwned = len(self.ownedEdges)

    # ===================================================================
    # Step 3: Vertex ownership
    # ===================================================================
    def _assign_vertices(self, ops):
        """
        Vertex v is owned by the rank that owns the most adjacent cells.
        Ties broken by lowest rank.
        """
        nVertices = ops.nVertices
        cellsOnVertex = ops.cellsOnVertex
        self.vertex_owner = np.full(nVertices, -1, dtype=np.int32)

        for v in range(nVertices):
            cells = cellsOnVertex[v]
            valid = cells[cells != -1]
            if len(valid) == 0:
                continue
            owners = self.cell_owner[valid]
            owners = owners[owners != -1]
            if len(owners) == 0:
                continue
            # Count votes per rank
            ranks, counts = np.unique(owners, return_counts=True)
            best = ranks[np.argmax(counts)]
            self.vertex_owner[v] = best

        self.ownedVertices = np.where(self.vertex_owner == self.rank)[0].astype(np.int32)
        self.nVerticesOwned = len(self.ownedVertices)

    # ===================================================================
    # Step 4: Ghost identification
    # ===================================================================
    def _identify_ghosts(self, ops):
        """
        Ghost elements are those not owned by me but referenced by my owned elements.

        Ghost cells:    neighbour cells of my owned cells (via edgesOnCell -> cellsOnEdge).
        Ghost edges:    edges of my owned cells (via edgesOnCell)
                        + edges of my owned vertices (via edgesOnVertex).
        Ghost vertices: vertices of my owned cells (via verticesOnCell)
                        + vertices that are endpoints of my owned edges (via verticesOnEdge).
        """
        # --- Ghost cells (iterate over owned CELLS, not owned edges) ---
        ghost_cells_set = set()
        for c_global in self.ownedCells:
            n_edges = ops.nEdgesOnCell[c_global]
            for j in range(n_edges):
                e = ops.edgesOnCell[c_global, j]
                for other_c in ops.cellsOnEdge[e]:
                    if other_c != -1 and self.cell_owner[other_c] != self.rank:
                        ghost_cells_set.add(int(other_c))
        self.ghostCells = np.array(sorted(ghost_cells_set), dtype=np.int32)
        self.nGhostCells = len(self.ghostCells)

        # --- Ghost edges ---
        ghost_edges_set = set()
        for c_global in self.ownedCells:
            n_edges = ops.nEdgesOnCell[c_global]
            for j in range(n_edges):
                e = ops.edgesOnCell[c_global, j]
                if self.edge_owner[e] != self.rank:
                    ghost_edges_set.add(int(e))
        for v_global in self.ownedVertices:
            if hasattr(ops, 'edgesOnVertex'):
                for j in range(ops.edgesOnVertex.shape[1]):
                    e = ops.edgesOnVertex[v_global, j]
                    if e == -1:
                        break
                    if self.edge_owner[e] != self.rank:
                        ghost_edges_set.add(int(e))
        self.ghostEdges = np.array(sorted(ghost_edges_set), dtype=np.int32)
        self.nGhostEdges = len(self.ghostEdges)

        # --- Ghost vertices (only endpoints of owned edges, ensures symmetry) ---
        ghost_vertices_set = set()
        for e_global in self.ownedEdges:
            for v in ops.verticesOnEdge[e_global]:
                if v != -1 and self.vertex_owner[v] != self.rank:
                    ghost_vertices_set.add(int(v))
        self.ghostVertices = np.array(sorted(ghost_vertices_set), dtype=np.int32)
        self.nGhostVertices = len(self.ghostVertices)

    # ===================================================================
    # Step 5: Build local index maps
    # ===================================================================
    def _build_local_maps(self):
        """
        Owned elements:  indices [0, nOwned)
        Ghost elements:  indices [nOwned, nOwned + nGhost)

        Build global_to_local and local_to_global maps for cells, edges, vertices.
        """

        def _make_maps(owned, ghosts, total_global):
            g2l = np.full(total_global, -1, dtype=np.int32)
            l2g = np.zeros(len(owned) + len(ghosts), dtype=np.int32)
            for i, g in enumerate(owned):
                g2l[g] = i
                l2g[i] = g
            offset = len(owned)
            for i, g in enumerate(ghosts):
                g2l[g] = offset + i
                l2g[offset + i] = g
            return g2l, l2g

        self.globalToLocalCell, self.localToGlobalCell = _make_maps(
            self.ownedCells, self.ghostCells, self.ops_global.nCells)
        self.globalToLocalEdge, self.localToGlobalEdge = _make_maps(
            self.ownedEdges, self.ghostEdges, self.ops_global.nEdges)
        self.globalToLocalVertex, self.localToGlobalVertex = _make_maps(
            self.ownedVertices, self.ghostVertices, self.ops_global.nVertices)

        self.nCellsLocal = self.nCellsOwned + self.nGhostCells
        self.nEdgesLocal = self.nEdgesOwned + self.nGhostEdges
        self.nVerticesLocal = self.nVerticesOwned + self.nGhostVertices

    # ===================================================================
    # Step 6: Build local topology (remap global -> local indices)
    # ===================================================================
    def _build_local_topology(self, ops):
        """
        For each topology array, remap global indices to local indices.
        Indices that are not local become -1.
        """
        _cell = lambda g: int(self.globalToLocalCell[g]) if g >= 0 else -1
        _edge = lambda g: int(self.globalToLocalEdge[g]) if g >= 0 else -1
        _vert = lambda g: int(self.globalToLocalVertex[g]) if g >= 0 else -1

        # --- cellsOnEdge: [nEdgesLocal, 2] ---
        cellsOnEdge_local = np.full((self.nEdgesLocal, 2), -1, dtype=np.int32)
        for e_local in range(self.nEdgesLocal):
            e_global = self.localToGlobalEdge[e_local]
            c0, c1 = ops.cellsOnEdge[e_global]
            cellsOnEdge_local[e_local, 0] = _cell(c0)
            cellsOnEdge_local[e_local, 1] = _cell(c1)
        self.cellsOnEdge_local = cellsOnEdge_local

        # --- edgesOnCell: [nCellsLocal, maxEdges] ---
        maxEdges = ops.maxEdges
        edgesOnCell_local = np.full((self.nCellsLocal, maxEdges), -1, dtype=np.int32)
        for c_local in range(self.nCellsLocal):
            c_global = self.localToGlobalCell[c_local]
            for j in range(maxEdges):
                e = ops.edgesOnCell[c_global, j]
                if e == -1:
                    break
                edgesOnCell_local[c_local, j] = _edge(e)
        self.edgesOnCell_local = edgesOnCell_local

        # --- verticesOnCell: [nCellsLocal, maxEdges] ---
        verticesOnCell_local = np.full((self.nCellsLocal, maxEdges), -1, dtype=np.int32)
        for c_local in range(self.nCellsLocal):
            c_global = self.localToGlobalCell[c_local]
            for j in range(maxEdges):
                v = ops.verticesOnCell[c_global, j]
                if v == -1:
                    break
                verticesOnCell_local[c_local, j] = _vert(v)
        self.verticesOnCell_local = verticesOnCell_local

        # --- cellsOnVertex: [nVerticesLocal, maxCellsOnVertex] ---
        maxCov = ops.cellsOnVertex.shape[1]
        cellsOnVertex_local = np.full((self.nVerticesLocal, maxCov), -1, dtype=np.int32)
        for v_local in range(self.nVerticesLocal):
            v_global = self.localToGlobalVertex[v_local]
            for j in range(maxCov):
                c = ops.cellsOnVertex[v_global, j]
                if c == -1:
                    break
                cellsOnVertex_local[v_local, j] = _cell(c)
        self.cellsOnVertex_local = cellsOnVertex_local

        # --- verticesOnEdge: [nEdgesLocal, 2] ---
        verticesOnEdge_local = np.full((self.nEdgesLocal, 2), -1, dtype=np.int32)
        for e_local in range(self.nEdgesLocal):
            e_global = self.localToGlobalEdge[e_local]
            v0, v1 = ops.verticesOnEdge[e_global]
            verticesOnEdge_local[e_local, 0] = _vert(v0)
            verticesOnEdge_local[e_local, 1] = _vert(v1)
        self.verticesOnEdge_local = verticesOnEdge_local

        # --- nEdgesOnCell: [nCellsLocal] ---
        nEdgesOnCell_local = np.zeros(self.nCellsLocal, dtype=np.int32)
        for c_local in range(self.nCellsLocal):
            c_global = self.localToGlobalCell[c_local]
            nEdgesOnCell_local[c_local] = ops.nEdgesOnCell[c_global]
        self.nEdgesOnCell_local = nEdgesOnCell_local

        # --- Geometry arrays (just slice/index) ---
        self.dcEdge_local = ops.dcEdge[self.localToGlobalEdge]
        self.dvEdge_local = ops.dvEdge[self.localToGlobalEdge]
        self.areaCell_local = ops.areaCell[self.localToGlobalCell]
        self.areaVertex_local = self._slice_vertex_field(ops.areaVertex)

        # --- Coordinate arrays ---
        self.lonCell_local = ops.lonCell[self.localToGlobalCell]
        self.latCell_local = ops.latCell[self.localToGlobalCell]
        self.lonEdge_local = ops.lonEdge[self.localToGlobalEdge]
        self.latEdge_local = ops.latEdge[self.localToGlobalEdge]
        self.lonVertex_local = self._slice_vertex_field(ops.lonVertex)
        self.latVertex_local = self._slice_vertex_field(ops.latVertex)

    def _slice_vertex_field(self, global_field):
        """Slice a vertex field that might need to handle 1D arrays."""
        return global_field[self.localToGlobalVertex]

    # ===================================================================
    # Step 7: Build exchange schedules
    # ===================================================================
    def _build_exchange_maps(self):
        """
        Precompute for each neighbor rank:
          - send indices (my owned elements they need)
          - recv indices (my ghost indices they own)
        """
        self.cell_send = self._build_send_map(
            self.ownedCells, self.cell_owner,
            self.ops_global.cellsOnEdge, self.ops_global.nEdgesOnCell,
            self.ops_global.edgesOnCell, self.ops_global.nEdges,
            'cell')
        self.cell_recv = self._build_recv_map(
            self.ghostCells, self.cell_owner, self.globalToLocalCell, 'cell')

        self.edge_send = self._build_send_map(
            self.ownedEdges, self.edge_owner,
            self.ops_global.cellsOnEdge, self.ops_global.nEdgesOnCell,
            self.ops_global.edgesOnCell, self.ops_global.nEdges,
            'edge')
        self.edge_recv = self._build_recv_map(
            self.ghostEdges, self.edge_owner, self.globalToLocalEdge, 'edge')

        self.vertex_send = self._build_send_map(
            self.ownedVertices, self.vertex_owner,
            self.ops_global.cellsOnEdge, self.ops_global.nEdgesOnCell,
            self.ops_global.edgesOnCell, self.ops_global.nEdges,
            'vertex')
        self.vertex_recv = self._build_recv_map(
            self.ghostVertices, self.vertex_owner, self.globalToLocalVertex, 'vertex')

    def _build_send_map(self, owned_globals, owner_array,
                        cellsOnEdge, nEdgesOnCell, edgesOnCell, nEdges,
                        elem_type):
        """
        Find which of MY owned elements are ghosts for each neighbor rank.
        My element is a ghost for rank R if it is adjacent to an element owned by R.
        """
        # Use sets to avoid duplicates (a cell may border multiple cells of same rank)
        send_map: Dict[int, set] = {r: set() for r in range(self.nprocs) if r != self.rank}

        for local_idx, g_elem in enumerate(owned_globals):
            if elem_type == 'cell':
                n_edges = nEdgesOnCell[g_elem]
                for j in range(n_edges):
                    e = edgesOnCell[g_elem, j]
                    for c in cellsOnEdge[e]:
                        if c != -1 and self.cell_owner[c] == self.rank:
                            continue
                        if c != -1 and self.cell_owner[c] != -1:
                            send_map[self.cell_owner[c]].add(local_idx)
            elif elem_type == 'edge':
                for c in cellsOnEdge[g_elem]:
                    if c != -1 and self.cell_owner[c] not in (-1, self.rank):
                        send_map[self.cell_owner[c]].add(local_idx)
                # Also send to ranks that own the edge's vertices.
                # Ghost edge identification includes edges reachable via vertex
                # adjacency, so the send map must match.
                for v in self.ops_global.verticesOnEdge[g_elem]:
                    if v != -1:
                        v_owner = self.vertex_owner[v]
                        if v_owner not in (-1, self.rank):
                            send_map[v_owner].add(local_idx)
            elif elem_type == 'vertex':
                if hasattr(self.ops_global, 'edgesOnVertex'):
                    for j in range(self.ops_global.edgesOnVertex.shape[1]):
                        e = self.ops_global.edgesOnVertex[g_elem, j]
                        if e == -1:
                            break
                        owner = self.edge_owner[e]
                        if owner not in (-1, self.rank):
                            send_map[owner].add(local_idx)

        return {r: np.array(sorted(idxs), dtype=np.int32)
                for r, idxs in send_map.items() if idxs}

    def _build_recv_map(self, ghost_globals, owner_array, global_to_local, elem_type):
        """
        For each ghost element, determine which rank owns it.
        Build recv map: {owner_rank: [local_ghost_indices]}
        """
        recv_map: Dict[int, List[int]] = {r: [] for r in range(self.nprocs) if r != self.rank}
        for g_elem in ghost_globals:
            owner = int(owner_array[g_elem])
            if owner != self.rank and owner != -1:
                local_ghost_idx = int(global_to_local[g_elem])
                recv_map[owner].append(local_ghost_idx)
        return {r: np.array(idxs, dtype=np.int32) for r, idxs in recv_map.items() if idxs}

    # ===================================================================
    # Step 8: Recompute auxiliary topology on local mesh
    # ===================================================================
    def _build_local_auxiliary(self):
        """Recompute edgeSignOnCell, edgesOnVertex, edgeSignOnVertex on local mesh."""

        # --- edgeSignOnCell ---
        edgeSignOnCell_local = np.zeros((self.nCellsLocal, self.ops_global.maxEdges),
                                        dtype=np.int32)
        for c in range(self.nCellsLocal):
            for j in range(self.nEdgesOnCell_local[c]):
                e = self.edgesOnCell_local[c, j]
                if e == -1:
                    break
                c0 = self.cellsOnEdge_local[e, 0]
                if c0 == c:
                    edgeSignOnCell_local[c, j] = 1
                else:
                    edgeSignOnCell_local[c, j] = -1
        self.edgeSignOnCell_local = edgeSignOnCell_local

        # --- edgesOnVertex, edgeSignOnVertex ---
        maxEv = 10  # generous max edges per vertex
        edgesOnVertex_local = np.full((self.nVerticesLocal, maxEv), -1, dtype=np.int32)
        edgeSignOnVertex_local = np.zeros((self.nVerticesLocal, maxEv), dtype=np.int32)

        # Build vertex->edges mapping from local edges
        vertex_edge_map = {v: [] for v in range(self.nVerticesLocal)}
        for e in range(self.nEdgesLocal):
            v0, v1 = self.verticesOnEdge_local[e, 0], self.verticesOnEdge_local[e, 1]
            if v0 != -1:
                vertex_edge_map[v0].append((e, 1))
            if v1 != -1:
                vertex_edge_map[v1].append((e, -1))

        for v in range(self.nVerticesLocal):
            edges = vertex_edge_map[v][:maxEv]
            for i, (e, sgn) in enumerate(edges):
                edgesOnVertex_local[v, i] = e
                edgeSignOnVertex_local[v, i] = sgn

        self.edgesOnVertex_local = edgesOnVertex_local
        self.edgeSignOnVertex_local = edgeSignOnVertex_local
        self.maxEv = maxEv

        # --- areaVertex: recompute for owned, copy for ghosts ---
        self.areaVertex_local = self._slice_vertex_field(self.ops_global.areaVertex)

        # --- angleEdge (for visualization / velocity reconstruction) ---
        self.angleEdge_local = np.zeros(self.nEdgesLocal)
        for e_local in range(self.nEdgesLocal):
            e_global = self.localToGlobalEdge[e_local]
            if hasattr(self.ops_global, 'angleEdge'):
                self.angleEdge_local[e_local] = self.ops_global.angleEdge[e_global]

    # ===================================================================
    # Step 9: Summary
    # ===================================================================
    def _print_summary(self):
        print(f"[Rank {self.rank:03d}] Cells: {self.nCellsOwned} owned + "
              f"{self.nGhostCells} ghost = {self.nCellsLocal} local")
        print(f"[Rank {self.rank:03d}] Edges: {self.nEdgesOwned} owned + "
              f"{self.nGhostEdges} ghost = {self.nEdgesLocal} local")
        print(f"[Rank {self.rank:03d}] Vertices: {self.nVerticesOwned} owned + "
              f"{self.nGhostVertices} ghost = {self.nVerticesLocal} local")
        nbrs = set(list(self.cell_send.keys()) + list(self.cell_recv.keys()))
        print(f"[Rank {self.rank:03d}] Neighbors: {sorted(nbrs)}")

    # ===================================================================
    # Halo Exchange Methods
    # ===================================================================

    def exchange_cells(self, field: np.ndarray) -> np.ndarray:
        """Fill ghost cell values via MPI. Modifies field in-place. Returns field."""
        self._halo_exchange(field, self.cell_send, self.cell_recv)
        return field

    def exchange_edges(self, field: np.ndarray) -> np.ndarray:
        """Fill ghost edge values via MPI."""
        self._halo_exchange(field, self.edge_send, self.edge_recv)
        return field

    def exchange_vertices(self, field: np.ndarray) -> np.ndarray:
        """Fill ghost vertex values via MPI."""
        self._halo_exchange(field, self.vertex_send, self.vertex_recv)
        return field

    def _halo_exchange(self, field, send_map, recv_map):
        """Deadlock-free halo exchange using Alltoall for size negotiation."""
        send_ranks = set(send_map.keys())
        recv_ranks = set(recv_map.keys())

        if not send_ranks and not recv_ranks:
            return

        # --- Step 1: Exchange buffer sizes via Alltoall (guarantees symmetry) ---
        send_counts = np.zeros(self.nprocs, dtype=np.int32)
        for r in send_ranks:
            send_counts[r] = len(send_map[r])
        recv_counts = np.zeros(self.nprocs, dtype=np.int32)
        self.comm.Alltoall(send_counts, recv_counts)

        # --- Step 2: Post receives (sizes known from Alltoall) ---
        requests = []
        recv_bufs = {}
        for r in range(self.nprocs):
            n = int(recv_counts[r])
            if n > 0:
                buf = np.empty(n, dtype=field.dtype)
                recv_bufs[r] = buf
                requests.append(self.comm.Irecv(buf, source=r, tag=200))
            else:
                recv_bufs[r] = None

        # --- Step 3: Post sends ---
        for r in send_ranks:
            send_idx = send_map[r]
            send_buf = np.ascontiguousarray(field[send_idx])
            requests.append(self.comm.Isend(send_buf, dest=r, tag=200))

        # --- Step 4: Wait for completion ---
        if requests:
            MPI.Request.Waitall(requests)

        # --- Step 5: Unpack received data into ghost slots ---
        for r in recv_ranks:
            buf = recv_bufs.get(r)
            if buf is not None:
                expected = len(recv_map[r])
                actual = len(buf)
                if actual != expected:
                    raise RuntimeError(
                        f"[R{self.rank}] recv size mismatch for rank {r}: "
                        f"expected={expected} actual={actual}. "
                        f"This indicates send/recv map asymmetry in domain decomposition."
                    )
                field[recv_map[r]] = buf


    # ===================================================================
    # Global reduction helpers
    # ===================================================================
    def global_sum(self, local_val: float) -> float:
        return float(self.comm.allreduce(local_val, op=MPI.SUM))

    def global_max(self, local_val: float) -> float:
        return float(self.comm.allreduce(local_val, op=MPI.MAX))

    def global_min(self, local_val: float) -> float:
        return float(self.comm.allreduce(local_val, op=MPI.MIN))

    # ===================================================================
    # Gather utilities (for visualization / output)
    # ===================================================================

    def _gather_field(self, local_field: np.ndarray, n_owned: int,
                      owner_array: np.ndarray, global_size: int,
                      block_partition: bool = True) -> np.ndarray:
        """
        Gather owned field values from all ranks to rank 0, ordered by global index.
        Uses manual point-to-point communication to avoid mpi4py buffer API issues.
        """
        send_buf = np.ascontiguousarray(local_field[:n_owned], dtype=np.float64)

        if self.rank == 0:
            result = np.zeros(global_size, dtype=np.float64)
            # Own data goes directly
            if block_partition:
                g_ids = np.arange(self.cell_starts[0], self.cell_ends[0], dtype=np.int32)
            else:
                g_ids = np.where(owner_array == 0)[0].astype(np.int32)
            result[g_ids] = send_buf

            # Receive from other ranks
            for r in range(1, self.nprocs):
                n_r = self.comm.recv(source=r, tag=500)
                buf = np.empty(n_r, dtype=np.float64)
                self.comm.Recv(buf, source=r, tag=501)
                if block_partition:
                    g_ids = np.arange(self.cell_starts[r], self.cell_ends[r], dtype=np.int32)
                else:
                    g_ids = np.where(owner_array == r)[0].astype(np.int32)
                result[g_ids] = buf
            return result
        else:
            # Send to rank 0
            self.comm.send(n_owned, dest=0, tag=500)
            self.comm.Send(send_buf, dest=0, tag=501)
            return None

    def gather_cell_field(self, local_field: np.ndarray) -> np.ndarray:
        return self._gather_field(local_field, self.nCellsOwned,
                                  self.cell_owner, self.ops_global.nCells,
                                  block_partition=True)

    def gather_edge_field(self, local_field: np.ndarray) -> np.ndarray:
        return self._gather_field(local_field, self.nEdgesOwned,
                                  self.edge_owner, self.ops_global.nEdges,
                                  block_partition=False)

    def gather_vertex_field(self, local_field: np.ndarray) -> np.ndarray:
        return self._gather_field(local_field, self.nVerticesOwned,
                                  self.vertex_owner, self.ops_global.nVertices,
                                  block_partition=False)

    def gather_diagnostics(self, local_diag: dict) -> dict:
        """Gather all diagnostic fields to rank 0 as global arrays."""
        global_diag = {}
        # Cell fields
        for key in ['h_total', 'ke', 'pe', 'div']:
            if key in local_diag:
                global_diag[key] = self.gather_cell_field(local_diag[key])
        # Edge fields
        for key in ['h_edge', 'u_tan']:
            if key in local_diag:
                global_diag[key] = self.gather_edge_field(local_diag[key])
        # Vertex fields
        for key in ['zeta', 'abs_vort']:
            if key in local_diag:
                global_diag[key] = self.gather_vertex_field(local_diag[key])
        return global_diag


# =====================================================================
# LocalOperators — MPI-aware wrapper around SphericalOperators kernels
# =====================================================================

class LocalOperators:
    """
    Mirrors SphericalOperators interface but operates on local (owned+ghost)
    topology. Each compute method exchanges the appropriate halo before
    calling the Numba kernel, ensuring ghost values are fresh.
    """

    def __init__(self, dd: DomainDecomposition):
        self.dd = dd

        # Expose topology attributes used by model / visualizer
        self.nCells = dd.nCellsOwned          # owned cells count (used for output sizing)
        self.nCellsLocal = dd.nCellsLocal
        self.nEdges = dd.nEdgesOwned
        self.nEdgesLocal = dd.nEdgesLocal
        self.nVertices = dd.nVerticesOwned
        self.nVerticesLocal = dd.nVerticesLocal
        self.maxEdges = dd.ops_global.maxEdges
        self.sphere_radius = dd.radius

        # Coordinate arrays (full local including ghosts, for coriolis / diagnostics)
        self.lonCell = dd.lonCell_local
        self.latCell = dd.latCell_local
        self.lonEdge = dd.lonEdge_local
        self.latEdge = dd.latEdge_local
        self.lonVertex = dd.lonVertex_local
        self.latVertex = dd.latVertex_local

        # Geometry (full local)
        self.areaCell = dd.areaCell_local
        self.dvEdge = dd.dvEdge_local
        self.dcEdge = dd.dcEdge_local
        self.areaVertex = dd.areaVertex_local
        self.angleEdge = dd.angleEdge_local

        # Topology (full local with ghost indices)
        self.cellsOnEdge = dd.cellsOnEdge_local
        self.edgesOnCell = dd.edgesOnCell_local
        self.verticesOnCell = dd.verticesOnCell_local
        self.cellsOnVertex = dd.cellsOnVertex_local
        self.verticesOnEdge = dd.verticesOnEdge_local
        self.nEdgesOnCell = dd.nEdgesOnCell_local
        self.edgeSignOnCell = dd.edgeSignOnCell_local
        self.edgesOnVertex = dd.edgesOnVertex_local
        self.edgeSignOnVertex = dd.edgeSignOnVertex_local

    # =================================================================
    # Halo exchange shortcuts
    # =================================================================
    def exchange_cells(self, f): return self.dd.exchange_cells(f)
    def exchange_edges(self, f): return self.dd.exchange_edges(f)
    def exchange_vertices(self, f): return self.dd.exchange_vertices(f)

    # =================================================================
    # Differential operators (wrapped with halo exchange)
    # =================================================================

    def compute_gradient(self, cell_field: np.ndarray) -> np.ndarray:
        """Gradient of cell-centered scalar -> edge normal component."""
        self.exchange_cells(cell_field)
        grad = SphericalOperators._gradient_numba(
            cell_field, self.cellsOnEdge, self.dcEdge, self.nEdgesLocal)
        return grad

    def compute_divergence(self, edge_field: np.ndarray) -> np.ndarray:
        """Divergence of edge flux -> cell-centered."""
        self.exchange_edges(edge_field)
        div = SphericalOperators._divergence_numba(
            edge_field, self.edgesOnCell, self.edgeSignOnCell,
            self.nEdgesOnCell, self.dvEdge, self.areaCell, self.nCellsLocal)
        return div

    def compute_curl(self, edge_field: np.ndarray) -> np.ndarray:
        """Curl of edge normal velocity -> vertex-centered vorticity."""
        self.exchange_edges(edge_field)
        curl = SphericalOperators._curl_numba(
            edge_field, self.edgesOnVertex, self.edgeSignOnVertex,
            self.dvEdge, self.areaVertex, self.nVerticesLocal)
        return curl

    # =================================================================
    # Interpolation operators (wrapped with halo exchange)
    # =================================================================

    def interpolate_cell_to_edge(self, cell_field: np.ndarray) -> np.ndarray:
        self.exchange_cells(cell_field)
        return SphericalOperators._interp_cell_to_edge_numba(
            cell_field, self.cellsOnEdge, self.nEdgesLocal)

    def interpolate_edge_to_cell(self, edge_field: np.ndarray) -> np.ndarray:
        self.exchange_edges(edge_field)
        return SphericalOperators._interp_edge_to_cell_numba(
            edge_field, self.edgesOnCell, self.nEdgesOnCell,
            self.areaCell, self.dvEdge, self.nCellsLocal)

    def interpolate_cell_to_vertex(self, cell_field: np.ndarray) -> np.ndarray:
        self.exchange_cells(cell_field)
        return SphericalOperators._interp_cell_to_vertex_numba(
            cell_field, self.cellsOnVertex, self.areaCell, self.nVerticesLocal)

    def interpolate_vertex_to_edge(self, vertex_field: np.ndarray) -> np.ndarray:
        self.exchange_vertices(vertex_field)
        return SphericalOperators._interp_vertex_to_edge_numba(
            vertex_field, self.verticesOnEdge, self.nEdgesLocal)

    # =================================================================
    # TRiSK-specific operators
    # =================================================================

    def compute_kinetic_energy_trisk(self, u_edge: np.ndarray) -> np.ndarray:
        """TRiSK kinetic energy at cell centers."""
        self.exchange_edges(u_edge)
        ke = np.zeros(self.nCellsLocal)
        for c in range(self.nCellsLocal):
            n_edges = self.nEdgesOnCell[c]
            u_sum = 0.0
            w_sum = 0.0
            for j in range(n_edges):
                e = self.edgesOnCell[c, j]
                if e == -1:
                    break
                w = self.dvEdge[e] * self.dcEdge[e]
                u_sum += u_edge[e] ** 2 * w
                w_sum += w
            if w_sum > 0:
                ke[c] = 0.5 * u_sum / w_sum
        return ke

    def reconstruct_tangential_velocity(self, normal_velocity: np.ndarray) -> np.ndarray:
        """TRiSK tangential velocity reconstruction."""
        zeta = self.compute_curl(normal_velocity)
        zeta_edge = self.interpolate_vertex_to_edge(zeta)
        tangential = zeta_edge * self.dcEdge * 0.5
        return tangential

    # =================================================================
    # Slicing helpers: get owned-only portion of a field
    # =================================================================
    def owned_cells(self, field: np.ndarray) -> np.ndarray:
        return field[:self.dd.nCellsOwned]

    def owned_edges(self, field: np.ndarray) -> np.ndarray:
        return field[:self.dd.nEdgesOwned]

    def owned_vertices(self, field: np.ndarray) -> np.ndarray:
        return field[:self.dd.nVerticesOwned]
