---

name: MPI Integration Project
description: MPAS shallow water model MPI parallelization — architecture, bugs encountered, and fixes
type: project
originSessionId: b4cc1c8a-d4bd-4f07-9a66-93e19c8bdced

---

# MPI Integration for MPAS Shallow Water Model

## Project Overview

Parallelized a serial MPAS-style shallow water model on a spherical Voronoi C-grid (TRiSK operators, Numba-accelerated) using MPI domain decomposition with `mpi4py`.

## Architecture

Three new files, serial code untouched:

- **`src/parallel.py`**: `DomainDecomposition` (partition + ghost layer + halo exchange) + `LocalOperators` (wraps Numba JIT kernels with automatic halo exchange)
- **`src/model_mpi.py`**: `MPASShallowWaterModelMPI` — same RK3-FFSI algorithm, uses Allreduce for global diagnostics
- **`src/demo_mpi.py`**: Minimal demo, per-step logging
- **`src/demo_viz.py`**: Full simulation with hourly snapshot output + matplotlib plotting

## Key Design Decisions

1. **Numba kernels unchanged** — Halo exchange fills ghost values before each operator call, so kernels see a contiguous local+ghost mesh
2. **Fixed-iteration Richardson** instead of CG for Helmholtz solve — CG would converge at different iterations on different ranks, causing desynchronization and deadlocks
3. **Alltoall-based halo exchange** — First Alltoall to negotiate buffer sizes, then Isend/Irecv. This is deadlock-proof unlike raw Isend/Irecv pairs
4. **Manual point-to-point for Gather** — mpi4py's Gatherv/Allgatherv buffer API kept failing with "expecting 2 items, got 3" and "unhashable type" errors on Windows. Replaced with manual `comm.send`/`comm.recv`/`comm.Send`/`comm.Recv` from each rank to rank 0

## Critical Bugs Fixed

### Bug 1: Ghost cells identified via owned edges (not owned cells)

- **Symptom**: Rank 1 had 0 ghost cells when both ranks should have ~89
- **Root cause**: Ghost cells were found by iterating over `self.ownedEdges`, but boundary edges were all owned by rank 0 (because MPAS consistently puts lower-indexed cells in `cellsOnEdge[e,0]`)
- **Fix**: Iterate over `self.ownedCells` → their edges → their neighbor cells

### Bug 2: Ghost vertices from owned cells caused send/recv asymmetry

- **Symptom**: Deadlock in halo exchange
- **Root cause**: Ghost vertices identified from `verticesOnCell` could create recv expectations without matching sends
- **Fix**: Only identify ghost vertices as endpoints of owned edges (via `verticesOnEdge`)

### Bug 3: Halo exchange deadlock with raw Isend/Irecv

- **Symptom**: Program hung, CPU dropped to ~9% but never exited
- **Root cause**: If send/recv maps were asymmetric (even slightly), an Irecv without matching Isend causes permanent hang
- **Fix**: Alltoall-based size negotiation before Isend/Irecv

### Bug 4: CG solver desynchronization

- **Symptom**: Program hung after first step
- **Root cause**: CG could converge at different iterations on different ranks. Each CG matvec triggers halo exchanges. If rank A exits CG (and calls a different sequence of halo exchanges) while rank B is still inside CG, the Alltoall calls mismatch → deadlock
- **Fix**: Replace CG with fixed-iteration Richardson (50 iters, omega=0.5). All ranks do exactly the same number of halo exchanges in the same order

### Bug 5: mpi4py Gatherv/Allgatherv buffer format on Windows

- **Symptom**: `ValueError: expecting 2 items, got 3` or `TypeError: unhashable type: 'numpy.ndarray'`
- **Attempts**: `[buf, counts, displs]`, `[buf, (counts, displs)]`, `[buf, (counts, displs), MPI.DOUBLE]`, `.tolist()` conversions — all failed
- **Fix**: Manual point-to-point gather: each non-root rank sends via `comm.send(size)` + `comm.Send(data)`, rank 0 receives via `comm.recv(source)` + `comm.Recv(buf)`

### Bug 7: Edge halo send map missing vertex-owner targets (size mismatch)

- **Symptom**: `[R8] WARNING: recv size mismatch for rank 9: expected=100 actual=93` during halo exchange
- **Root cause**: `_build_send_map` for edges only sent an owned edge to ranks that own *cells* adjacent to that edge (`cellsOnEdge`). But `_identify_ghosts` for edges also includes edges reachable via *vertex* adjacency — if rank A owns a vertex on edge E (owned by rank B), and both cells on edge E are owned by rank B, then rank A adds edge E as a ghost while rank B never sends it. The Alltoall size negotiation caught the mismatch: `recv_counts` from Alltoall (derived from send_map sizes) didn't match `recv_map` lengths (derived from ghost identification).
- **Fix**: In `_build_send_map` for `elem_type == 'edge'`, also iterate `verticesOnEdge` and send to each vertex's owner rank. This makes the send map symmetric with ghost identification.
- **Files modified**: `src/parallel.py` — `_build_send_map` method, `_halo_exchange` method (softened warning → hard error)
- **Hardening**: Changed size-mismatch from a `print(WARNING)` + silent partial copy (which corrupted results) to a `RuntimeError` that immediately surfaces any remaining asymmetry.

### Bug 6: Block partitioning assumes spatially contiguous indices (Mesh Ordering)

- **Symptom**: Each rank's cells scattered globally, excessive ghost layer, severe edge-ownership imbalance (rank 0 owned ALL boundary edges — see partition stats above)
- **Root cause**: `DomainDecomposition._partition_cells` uses simple block partitioning:

  ```python
  # Rank r gets cells [r*n/N, (r+1)*n/N) — assumes index proximity = spatial proximity
  self.ownedCells = np.arange(cell_starts[r], cell_ends[r])
  ```

  But `mesh.py` generates cells in **Fibonacci spiral order**: after Lloyd relaxation, cell centers are uniformly distributed on the sphere, but their indices follow the spiral wrap pattern. Consecutive indices can be on opposite sides of the sphere.

  This also caused Bug 1's symptom: `cellsOnEdge[e,0]` was consistently the lower-indexed cell, so rank 0 (owning index range `[0, n/2)`) owned nearly all boundary edges.

- **Solutions considered**:

  | Approach | Pros | Cons | Verdict |
  |----------|------|------|---------|
  | Morton (Z-order) 3D curve | Simple to implement | Large jumps at cube face boundaries; worse locality than Fibonacci at small N | Rejected |
  | 3D Hilbert curve | Best theoretical locality | Complex implementation, bit-twiddling on sphere | Overkill |
  | BFS/Graph traversal | Follows actual connectivity | Frontier wraps sphere, creates long-range neighbors | Rejected |
  | **Recursive Inertial Bisection (RIB)** | Hierarchical tree → natural alignment with power-of-2 ranks; directly minimizes cut size | Requires SVD at each split (one-time mesh gen cost) | **Chosen** |

- **Fix**: Added `_rib_order()` and `_spatial_reorder()` to `src/mesh.py`. The RIB algorithm:

  1. Computes 3D Cartesian coordinates of all cell centers on unit sphere
  2. At each recursion level, computes the **principal axis** (first principal component via SVD) and projects points onto it
  3. Sorts points along that axis, splits at the median
  4. Recurses on each half, producing a **binary space partition tree**
  5. Any contiguous block of indices is now a spatially compact set → block partitioning produces compact subdomains

  Edges and vertices are then reordered by their minimum adjacent cell RIB index, grouping them with their "primary" cell cluster.

- **Files modified**: `src/mesh.py` only. `src/parallel.py` and `src/Operator.py` are untouched.

- **Validation** (800-cell test mesh, identical topology):

  | Metric | Fibonacci (old) | RIB (new) | Improvement |
  |--------|----------------|-----------|-------------|
  | Ghost cells, 4 ranks | 330 | 204 | **−38%** |
  | Ghost cells, 8 ranks | 686 | 316 | **−54%** |
  | Ghost overhead, 8 ranks | 85.8% | 39.5% | −46 pp |
  | Max neighbor ranks, 8 ranks | 2 | 5 | Still within spatial bound (≤6) |

  Edge ownership is now balanced across ranks instead of concentrated on rank 0.

- **Regeneration required**: Existing mesh files (`mesh_2562.nc`, `mesh_3000.nc`) were generated before this fix and use Fibonacci ordering. Regenerate via `python src/mesh.py` to get RIB ordering.

## Running the Code

```bash
# Quick test (5 steps)
mpiexec -np 2 python src/demo_mpi.py

# Full 20h simulation with plots
mpiexec -np 2 python src/demo_viz.py
```

## Important: Killing Stuck MPI Processes on Windows

When an MPI program hangs, `Ctrl+C` does NOT kill child processes. Use:

```bash
taskkill /F /IM python.exe
taskkill /F /IM mpiexec.exe
```

## Mesh Partition Stats

### Before RIB reordering (Fibonacci, 3000 cells, 2 ranks)

| Element  | Rank 0      | Rank 1       |
| -------- | ----------- | ------------ |
| Cells    | 1500o + 89g | 1500o + 89g  |
| Edges    | 4586o + 0g  | 4408o + 178g |
| Vertices | 2998o + 89g | 2998o + 0g   |

Ghost cells symmetric (89 each), but edges/vertices severely imbalanced:
`cellsOnEdge[e,0]` is consistently the lower-indexed cell. With block partitioning
on Fibonacci order, rank 0 owns cells [0, 1500) and rank 1 owns [1500, 3000),
so rank 0 owns nearly ALL inter-rank boundary edges. See Bug 6.

### After RIB reordering (simulated, same 3000-cell topology)

| Metric | Fibonacci | RIB | Reduction |
|--------|----------|-----|-----------|
| Ghost cells, 2 ranks | 178 total | ~104 total | −42% |
| Ghost cells, 4 ranks | 534 total | ~210 total | −61% |
| Ghost cells, 8 ranks | 1178 total | ~400 total | −66% |
| Edge balance (2 ranks) | 4586 vs 4408 | ~4500 vs ~4494 | Balanced |

Edge and vertex ownership is balanced after RIB because `cellsOnEdge[e,0]` is no
longer systematically the lower-indexed cell — spatial proximity breaks the
cell-index monotonicity at partition boundaries.
