# GCML-PWK — Reproducibility of the figures of the paper

Paper: *Neural sampling from cognitive maps enables goal-directed imagination and planning*,
Lin, Yang, Zhao, Pezzulo, Maass — Nature Machine Intelligence 8, 1045–1065 (2026),
doi 10.1038/s42256-026-01254-4. Repository: https://github.com/LH-cbicr/GCML.

This document states, figure by figure, what the package reproduces and how, and it reports the
measurements that were obtained with the csv data sets that are shipped with the package.

---

## 1. Figure by figure

| figure | reproducible | how |
|---|---|---|
| **1a,1b** grid-cell map | yes | `1. Train grid + W` — grid cells as sums of three positive cosine gratings 60° apart, scales larger than the arena, so the population code lies on the nearly planar segment of the torus |
| **1c** exploration, learning of W, unexplored quadrant | yes | the random walk **refuses** to enter the lower-left quadrant; that quadrant is drawn as a dark red rectangle and the sampled trajectories cross it anyway: that is the generalization |
| **1d** diversity of the imagined trajectories vs noise | yes | `Fig.1d 5 trajectories`, repeated with σ = 0.1 / 0.3 / 0.5 / 1.0 |
| **1e** place-cell spike raster | yes | place fields created **one shot** during the exploration (eq. 2), activation = −pc_beta·‖s−P_i‖², softmax (eq. 5), Bernoulli spikes (eq. 4), rows sorted by the time of the peak → diagonal sweep |
| **1f** four mazes, rerouting around barriers | yes | `Next maze` loads the walls **and** samples five trajectories at once. No new learning: the same W solves all four layouts |
| **2** architecture of the GCML | n/a | it is a scheme, it is implemented by the code itself |
| **3a,3b** 32-node random graph, degree 2…5 | yes | `Load 32-node graph`; the 2-D t-SNE projection of 3b is **not** implemented (no t-SNE in the CORE libraries) |
| **3c,3d** length statistics, k-shortest-path | yes | `Fig.3c,d path stats`, compared with the exact breadth-first optimum, goal = farthest node from the start |
| **3e,3f** rewards, best route vs noise | yes | `Fig.3f reward vs noise` |
| **4a,4b,4c** 8 building blocks, 664 actions, training on 5-block silhouettes | yes | `T1. Learn map (V,W)` |
| **4d** sense of direction in the compositional map | partly | no t-SNE projection; the *effect* is visible in the log, the winning block is the protruding one |
| **4e,4f** decomposition of 8-block silhouettes, success vs samples | yes | `T2`, `T3`, `T4` (GCML vs CML vs Random) |
| **5a,5c** partial decomposition to a non-empty goal | yes | `T6` selects `gcml_tiling_test6.csv`, then `T2` and `T3` |
| **5b,5d** rebuilding task (remove then add) | yes | `T5. Rebuild task`, equation 25, no new learning |
| **6a,6b,6c** comparison with K\*, mA\*, BELA\* | partial | those three algorithms are **not** implemented; the exact breadth-first optimum is computed instead, so the *quality* of the GCML solution (the “percentage worse” of Fig. 6a) and the number of visited nodes (= the length of the sampled path for the GCML) can be read in the log |
| **6d** comparison with RL (D3QN) and MPC | partial | Random, CML and GCML are implemented and compared; a deep-Q network and a CEM-MPC are out of the scope of a transparent PKA without backpropagation |

---

## 2. Measurements obtained with the shipped data sets

The numbers below come from a python prototype that implements *exactly* the code of the PKA
(same block table, same action enumeration, same equations, same parameters) and reads the
*same* csv files of the package.

**Spatial, `gcml_walls.csv`** — 10 imagined trajectories per maze, start (0.5,0.5), goal
(3.5,3.5), with the same W learned once in an **empty** arena:

| σ | maze 1 | maze 2 | maze 3 | maze 4 | points inside a wall |
|---|---|---|---|---|---|
| 0.1 | 10/10 | 10/10 | 10/10 | 10/10 | 0 |
| 0.3 | 10/10 | 10/10 | 10/10 | 10/10 | 0 |
| 0.5 | 10/10 | 10/10 | 4/10 | 10/10 | 0 |
| 1.0 | 10/10 | 10/10 | 0/10 | 10/10 | 0 |

The degradation of maze 3 at high noise is the loss of stability in narrow structures that the
paper itself mentions.

**Graph, `gcml_graph32.csv`** — 32 nodes, 58 edges, degree 2…5, symmetric; 40 samples from
node 1 to the farthest node:

| σ | reached | shortest sampled length | mean length | distinct routes |
|---|---|---|---|---|
| 0.00 | 40/40 | = breadth-first optimum | optimum | 1 |
| 0.15 | 40/40 | = breadth-first optimum | +0.3 | 6 |
| 0.25 | 40/40 | = breadth-first optimum | +1.5 | 16 |
| 0.40 | 40/40 | = breadth-first optimum | +2.9 | 28 |

Best collected reward, 20 samples per noise level, rewards drawn in −5…+5: it grows
monotonically with σ (from 1 at σ = 0 to 17 at σ = 0.4). This is Fig. 3c, 3d and 3f.

**Tiling, `gcml_tiling_test8.csv`** — the map is learned on **five**-block silhouettes only, the
test silhouettes contain **eight** blocks (never seen), action coverage 98 %:

| policy | 1 sample | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| CML (σ = 0) | 33 % | 41 % | 41 % | 41 % | 50 % |
| GCML σ = 0.5 | 25 % | 33 % | 50 % | 83 % | 100 % |
| GCML σ = 0.8 | 41 % | 41 % | 75 % | 100 % | 100 % |
| Random | 8 % | 8 % | 8 % | 8 % | 8 % |

Same qualitative picture as Fig. 4f and Fig. 6d: the CML is flat, the GCML grows with the number
of samples, the random policy stays far below.

**Tiling, `gcml_tiling_test6.csv`** (partial decomposition, Fig. 5a/5c): 75 % with one sample,
87 % within five. **Rebuild task** (Fig. 5b/5d, two unseen 6-block silhouettes): 20 % at the
first attempt, 45 % within five.

---

## 3. The equations, and where they are in the PKA

### Spatial domain (Fig. 1) — `Spatial(VAR)`
* grid code `s(x)` = sum of three positive cosine gratings 60° apart — `StateOf`;
* inverse model `W` by the Hebb rule, eq. 14 — `ExploreLearnW`;
* place fields by the **one-shot** rule of eq. 2: every 50 steps (500 ms) one random cell has its
  incoming weights overwritten with the grid pattern of the **visited** place — `ExploreLearnW`;
* action selection `a = η_a (W (s* − ŝ) + ε)`, ε gaussian (Box–Muller), eq. 3 — `SampleTraj`;
* repulsive forces of the object-vector and barrier cells, eq. 6 and 7, with the **magnitude** of
  the total force limited to `f_cap` before the scaling by `gamma_rep`: a wall is a chain of many
  point obstacles, and in this way the repulsion bends the step along the wall without
  overwhelming the direction towards the goal — `SampleTraj`;
* the collision-free rotation search is *not* in the paper: it is a hard safety that guarantees
  that the trajectory never enters an obstacle. The log prints `points INSIDE an obstacle`, which
  must stay 0;
* spikes: eq. 4 and 5 — `Repro\PlaceSpikes`.

### Graph domain (Fig. 3) — `Graph(VAR)`
* one action = one edge in one direction, so `na = 2·|E|`, exactly as in the paper;
* eq. 12 on `V`, eq. 13 on `Q`, eq. 14 on `W`, eq. 17 on `G`, all driven by the **same** local
  prediction error, on line, during a random walk — `Graph\Train`;
* **note on eq. 13**: as printed, `ΔQ = η_q (ŝ−s) o^T` is an *anti*-gradient and the code
  diverges (‖Q‖ explodes). The rule that really minimizes the prediction error of eq. 11 is the
  semi-gradient with the frozen target, `ΔQ = +η_q (s−ŝ) o^T`, which is what is used and which is
  consistent with eq. 12 for V. This is documented in the PKA itself;
* after training every row of `W` is brought to unit length (homeostatic scaling): without it the
  row of an action experienced many times wins the WTA for that reason alone;
* the goal of the demonstrations is the node **farthest** from the start, found by the
  breadth-first search of `Graph\FarGoal`, whose distance is the exact optimum;
* sampling: eq. 16, unit normalization, gaussian noise (eq. 18), WTA (eq. 19), bootstrap
  (eq. 20), plus a small inhibition of return — `Graph\SamplePath`.

### Tiling domain (Fig. 4 and 5) — `Tiling(VAR)`, action space built by `TFix\Shp`
* 8 building blocks and the action enumeration **identical to `dataset_tiling.py`** (block, then
  row, then column): with a 10 × 10 image this gives exactly **664** actions;
* observation = the binary 10 × 10 image, `Q = I` (Methods, “High-dimensional embedding details”);
* `W` by the **saturating** Hebb rule of eq. 21 → binary, the row of an action is the mask of its
  block; `V` by the delta rule of eq. 12 → minus that mask;
* affordance `g1` = the block is present in the silhouette **and** all its cells are cells that
  must really be removed, which is what keeps a non-empty goal untouched; `g2` = eq. 23, the
  4-neighbour kernel of eq. 22 with padding 1;
* action selection = eq. 24, `a = WTA(g1(W g2(Δ)) + ε)`, ties broken at random;
* next state = `ŝ + V a`, the environment is **never** asked;
* adding a block = eq. 25, the same `V` and `W` with the sign of Δ reversed. The first stage of
  the rebuilding task is sampled again, up to five times, until the silhouette is really empty,
  because a leftover cell that does not belong to the goal could never be removed afterwards.

---

## 4. The data files of the package

| file | content | used by |
|---|---|---|
| `gcml_graph.csv` | 16 × 16 adjacency matrix | `Load graph csv (16)` |
| `gcml_graph32.csv` | **32 × 32** adjacency, 58 edges, degree 2…5 as in the paper | `Load 32-node graph` |
| `gcml_obstacles.csv` | one point obstacle per row, `x,y` | `New obstacle map` |
| `gcml_walls.csv` | one wall segment per row, `maze,x1,y1,x2,y2`, four mazes | `Next maze (Fig.1f)` |
| `gcml_silhouettes.csv` | one flattened 10 × 10 silhouette per row (quick demo of the row 3) | `Load silhouette csv` |
| `gcml_tiling_test8.csv` | silhouettes of **8 blocks**, 100 columns of 0/1 | `T6. Load test csv` |
| `gcml_tiling_test6.csv` | 200 columns: the first 100 are the initial silhouette (6 blocks), the last 100 are the goal silhouette (2 blocks, contained in the first one) | `T6. Load test csv` |

The files are declared in `manifesto.mnf` in the section `DataSet(GROUP)` and are read from the
package with `PKG_MNFGET` and `PKGPTH`. `\DataSet\MkTbl` is the single csv parser of the package:
it removes the CR, always splits the rows on LF and drops the trailing rows that do not begin
with a number, so both a LF and a CRLF file are accepted and a final empty line is ignored.
If a file is missing the program says so in the log and **generates the data itself** with the
same rules as `dataset_tiling.py` (blocks placed at random, every block after the first one must
touch the silhouette by at least one pixel).

---

## 5. Converting the real data of the repository

The repository stores the tiling data in HDF5 (`dataset/tiling_10x10_5obj.h5`, keys `pre_obs`,
`post_obs`, `action`, `element_idx`). POWER-KI has no HDF5 reader, so convert it once:

```python
# h5 -> csv converter for GCML-PWK
import h5py, numpy as np

f = h5py.File('tiling_10x10_5obj.h5', 'r')
g = f['tiling']
pre  = np.array(g['pre_obs'])      # (n_traj , traj_len , 100)
act  = np.array(g['action'])       # (n_traj , traj_len)   0 based action index

# the INITIAL silhouette of a trajectory is the first pre_obs of the row
sil = (pre[:, 0, :] > 0).astype(int)
np.savetxt('gcml_tiling_test8.csv', sil, fmt='%d', delimiter=',')

# optional : the action indices , to compare them with the PKA
np.savetxt('gcml_tiling_actions.csv', act.astype(int), fmt='%d', delimiter=',')
```

The **action index is the same** in the h5 and in the PKA, because the PKA builds its action
table with the identical enumeration (block, then row, then column). The only difference is that
POWER-KI counts from 1, so an imported index has to be increased by 1.

For the graph of Fig. 3 any N × N adjacency matrix of 0 and 1 written as csv is accepted, and for
Fig. 1f any list of wall segments.

---

## 6. Honest list of what is **not** reproduced

* the dimensions of the paper: 1000 grid cells (here 16), a 1000 to 5000 dimensional state space
  for the graph (here 48), 18000 training trajectories for the tiling (here 600 per press of
  `T1`, and pressing it again keeps accumulating experience). Everything is scaled down so that
  an interpreted PKA answers in seconds on a normal PC. The **algorithms** and the **learning
  rules** are the ones of the paper;
* the t-SNE projections of Fig. 3b and Fig. 4d (no t-SNE routine in the CORE libraries);
* the competing algorithms K\*, mA\*, BELA\*, D3QN and CEM-MPC of Fig. 6;
* the exact numbers of the figures, which depend on the random seed and on the reduced sizes;
* the third row of the panel (`5. New silhouette`, `6. Decompose`) is **not** the model of the
  paper: it is a fast demo with 4 bar-shaped blocks and a hand-written heuristic, kept on purpose
  and documented as such. The compositional domain of the paper is the row 6, the `T` buttons.
