# GCML-PWK-Neuromorfico-04 </br> Neural sampling from cognitive maps

**A native [POWER-KI](https://github.com/POWER-KI) implementation of the Generative Cognitive Map Learner (GCML)**

Goal-directed imagination and planning through neural sampling from learned cognitive maps —
spatial navigation, abstract graph problem-solving and compositional (tiling) tasks, all driven
by simple **local** synaptic rules, with **no backpropagation** and **no deep network**.

![status](https://img.shields.io/badge/build-21-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![language](https://img.shields.io/badge/language-POWER--KI-orange)

![GCML-PWK main window](MainPage.png)

*The single-window application: on the left the drawing canvas (here a spatial trajectory bending
around the obstacles), on the right the control buttons for the three domains and the paper
figures, the noise (sampling temperature) box, the built-in help panel and the status/result log.*

---

## 1. Reference to the paper

This package reproduces, figure by figure, the model presented in:

> **Neural sampling from cognitive maps enables goal-directed imagination and planning**
> Hui Lin, Yukun Yang, Rong Zhao, Giovanni Pezzulo & Wolfgang Maass
> *Nature Machine Intelligence* **8**, 1045–1065 (2026)
> DOI: [10.1038/s42256-026-01254-4](https://doi.org/10.1038/s42256-026-01254-4)
> Open Access (CC BY 4.0)

Original authors' code & data:
- GitHub: **https://github.com/LH-cbicr/GCML**
- Zenodo: https://doi.org/10.5281/zenodo.19370442

The paper integrates three facets of brain intelligence — **cognitive maps**, **stochastic
computing** and **compositional coding** — into a transparent neural network that learns online
from its own experience using only biologically plausible local synaptic plasticity, suited for
energy-efficient neuromorphic / in-memory hardware. It shows that a core feature of brain
intelligence — generating solutions to problems never encountered before — does **not** require
deep networks or LLMs.

---

## 2. What the program does

GCML-PWK is a single-window interactive application (an ASSEMBLY `GCML.pka` + a native GUI
`MainUI.pki`) that learns a **cognitive map** and then uses it to **imagine**, step by step, a
route towards a goal — *without executing anything in the environment*: each next state is
predicted internally by the model itself (bootstrapping). Because Gaussian noise is added to the
action eligibility, every run yields a **different but still goal-directed** solution: this is the
"goal-directed imagination" of the paper.

**One map is learned once; then it can be sampled many times, producing many different solutions
with no re-training.**

Three paper domains are implemented (plus a fast non-paper demo):

| Domain | Paper figure | What it demonstrates |
|---|---|---|
| **1) Spatial** — 2D grid-cell arena | Fig. 1 | Imagined trajectories to a goal, diversity vs noise, place-cell spike raster, flexible rerouting around barriers, generalization into an unexplored quadrant |
| **2) Graph** — abstract 32-node problem space | Fig. 3 | Menu of near-shortest paths (heuristic *k*-shortest-path), reward-maximizing routes |
| **3) Compositional (Tiling)** — 8 blocks, 664 actions | Fig. 4 & Fig. 5 | Decomposition of unseen silhouettes, partial decomposition to a non-empty goal, rebuilding (remove + add) |
| *Quick demo* (row 3) | — | *Not* the paper model: a fast 4-bar heuristic, kept for illustration only |

### How to use it — Train first, then Sample

Every domain has a **Train** step (left button) **before** its **Sample** step. Training is done
**once**; then Sample can be pressed repeatedly and returns different solutions from the **same**
map. While a command runs, the top line blinks orange and turns to a steady green `READY` when
done.

Suggested tour:

- **Row 1 — SPATIAL**
  1. `1. Train grid + W` — builds the grid-cell map, learns the inverse model `W`, creates place fields (one-shot).
  2. `2. Sample trajectory` — imagines one route around the obstacles. Press repeatedly: different every time.
  - `New obstacle map` — new random obstacles (or `gcml_obstacles.csv`); **no** new training needed.
- **Row 2 — GRAPH**
  3. `3. Build + learn map` — random 32-node graph (degree 2…5); learns `Q, V, W, G`.
  4. `4. Sample path` — imagines a route from node 1 to the **farthest** node (BFS optimum printed in the log).
  - `Load graph csv (16)` — reads the small 16-node graph.
- **Row 3 — COMPOSITIONAL (quick demo)** — `5. New silhouette`, `6. Decompose`, `Load silhouette csv`.
- **Row 4 — FIG.1d / 1e / 1f** — `Fig.1d 5 trajectories`, `Fig.1e spike raster`, `Next maze (Fig.1f)`.
- **Row 5 — FIG.3** — `Load 32-node graph`, `Fig.3c,d path stats`, `Fig.3f reward vs noise`.
- **Row 6 — FIG.4 & FIG.5 (paper compositional domain)** — `T1. Learn map (V,W)`, `T2. New silhouette 8BB`, `T3. Decompose`, `T4. Success rates`, `T5. Rebuild task`, `T6. Load test csv`.

**Noise σ (sampling temperature)** is set in the text box:
- Spatial: **0.1 – 0.3** (normalized utility)
- Graph: **0.15 – 0.25** (normalized utility)
- Tiling: **0.5 – 1.5** (utility is a raw pixel count, not normalized)

The left panel contains an extensive built-in help (what each button does, the equations used,
how to read every picture and log line). The right text box shows the numeric result of the last
action.

### A few experiments to try
- Train once, Sample 5–10× at σ = 0.3: the solution changes every time, though the map is never re-trained.
- Set σ = 0 and Sample repeatedly: always identical (deterministic CML); then σ = 0.3: variety appears.
- Press `Fig.1d` at σ = 0.1, 0.3, 0.5, 1.0: you draw the four panels of Fig. 1d.
- Press `Next maze` four times: the **same** map copes with four barrier layouts with no re-training.
- Load the 32-node graph, `Fig.3c,d` at σ = 0.15 then 0.25: compare the histograms vs the BFS optimum.
- In tiling, compare `T4` at σ = 0.5 and 1.5: more noise costs quality on the first sample but wins with several samples.

---

## 3. How the paper's algorithms are implemented

All three domains share the GCML core: embeddings **Q** (observation), **V** (action, forward
model), the inverse model **W**, and the affordance gating **G**, learned by local delta / Hebb
rules, then used for goal-directed sampling via utility → affordance gating → noise → winner-take-all
→ bootstrapping.

### Spatial domain (Fig. 1) — `Spatial(VAR)`
- **Grid code** `s(x)` = sum of three positive cosine gratings 60° apart, scales larger than the
  arena, so the population code lies on the nearly planar segment of the torus (Fig. 1b) — `StateOf`.
- **Inverse model W** by the Hebb rule (eq. 14) — `ExploreLearnW`.
- **Place fields** by the **one-shot** rule (eq. 2): every 50 steps (~500 ms) one random cell has
  its incoming weights overwritten with the grid pattern of the **visited** place — `ExploreLearnW`.
- **Action selection** `a = η_a (W (s* − ŝ) + ε)`, ε Gaussian via Box–Muller (eq. 3) — `SampleTraj`.
- **Repulsive forces** of the object-vector / barrier cells (eq. 6, 7): a wall is a chain of point
  obstacles, so the **magnitude** of the total force is capped (`f_cap`) before scaling by
  `gamma_rep`, bending the step *along* the wall without overwhelming the goal direction — `SampleTraj`.
- **Spikes**: softmax firing probability (eq. 5) and Bernoulli spikes (eq. 4) — `Repro\PlaceSpikes`.
- A collision-free rotation search is added as a **hard safety** (not in the paper); the log's
  `points INSIDE an obstacle` must stay **0**.
- A quarter of the arena is **never** visited during learning, yet imagined trajectories cross it
  (Fig. 1c generalization).

### Graph domain (Fig. 3) — `Graph(VAR)`
- **One action = one edge in one direction**, so `na = 2·|E|`, exactly as in the paper.
- eq. 12 on `V`, eq. 13 on `Q`, eq. 14 on `W`, eq. 17 on `G` — all driven by the **same** local
  prediction error, online, during a random walk — `Graph\Train`.
- **Note on eq. 13**: as printed, `ΔQ = η_q (ŝ−s) oᵀ` is an *anti*-gradient and the code would
  diverge (‖Q‖ explodes). The rule that actually minimizes the eq. 11 prediction error is the
  **semi-gradient with frozen target**, `ΔQ = +η_q (s−ŝ) oᵀ`, consistent with eq. 12 for V — this
  is what is used and documented in the PKA.
- After training, every row of `W` is brought to unit length (**homeostatic scaling**): otherwise
  a frequently experienced action would win the WTA just for that reason.
- The demonstration goal is the node **farthest** from the start (BFS in `Graph\FarGoal`), whose
  distance is the exact optimum used for comparison.
- **Sampling**: eq. 16, unit normalization, Gaussian noise (eq. 18), WTA (eq. 19), bootstrap
  (eq. 20), plus a small inhibition of return — `Graph\SamplePath`.

### Tiling domain (Fig. 4 & 5) — `Tiling(VAR)`, action space built by `TFix\Shp`
- **8 building blocks** and the action enumeration **identical to `dataset_tiling.py`** (block,
  then row, then column): a 10×10 image gives exactly **664** actions.
- Observation = binary 10×10 image, **Q = I** (Methods, "High-dimensional embedding details").
- **W** by the **saturating** Hebb rule (eq. 21) → binary; each row becomes the mask of its block.
  **V** by the delta rule → minus that mask, so it predicts the silhouette after removal.
- **Affordance** `g1` = block present **and** all its cells must really be removed (this keeps a
  non-empty goal untouched); `g2` = eq. 23 with the 4-neighbour kernel of eq. 22, padding 1.
- **Action selection** = eq. 24, `a = WTA(g1(W g2(Δ)) + ε)`, ties broken at random (lateral inhibition).
- **Next state** = `ŝ + V a`; the environment is **never** queried.
- **Adding a block** = eq. 25, the same `V` and `W` with the sign of Δ reversed. The rebuild task
  first samples the decomposition (up to 5×) until the silhouette is truly empty, then adds blocks.

### Reproducibility measurements (from a Python prototype using the *same* code and CSVs)
- **Spatial** (`gcml_walls.csv`): 10/10 goals reached for σ ≤ 0.3 across all four mazes; 0 points
  inside a wall. Maze 3 degrades at high σ — the narrow-structure instability the paper notes.
- **Graph** (`gcml_graph32.csv`): all samples reach the goal; distinct routes grow with σ
  (1 → 6 → 16 → 28), best collected reward rises monotonically with σ (Fig. 3c/3d/3f).
- **Tiling** (`gcml_tiling_test8.csv`, trained on 5-block, tested on unseen 8-block, ~98% action
  coverage): GCML grows with the number of samples (up to 100%), CML is flat, Random stays low
  (Fig. 4f / Fig. 6d).

See **`GCML-REPRODUCIBILITY.md`** for the full figure-by-figure table, the exact equations and
where they live in the PKA, and an **honest list of what is *not* reproduced** (paper-scale
dimensions, t-SNE projections of Fig. 3b/4d, the competing algorithms K\*, mA\*, BELA\*, D3QN,
CEM-MPC of Fig. 6). Everything is scaled down (16 grid cells, 48-D graph state, 600 tiling
trajectories per `T1`) so an interpreted PKA answers in seconds on a normal PC — but the
**algorithms and learning rules are those of the paper**.

---

## 4. Real-time example: Ping-Pong GCML — neuromorphic online learning in action 🏓

![PingPong-GCML main window](PingPong.png)

While the three domains above learn a map **once** and then sample from it offline, the companion
package **Ping-Pong GCML** puts the very same neuromorphic machinery to work **live, at 60 Hz**,
inside a running game. It is the most direct demonstration of *why* local-plasticity cognitive
maps matter for edge / neuromorphic hardware: **the agent learns while it plays, and re-adapts on
the fly when the world changes — no re-training, no gradient, no dataset.**

▶️ **Watch the video demo:**
[**PingPong-GCML.mp4**](https://github.com/POWER-KI/GCML-PWK-Neuromorfico-04/raw/main/PingPong-GCML.mp4)

⬇️ **Download the package:**
[**PINGPONG-GCML.pwk**](https://github.com/POWER-KI/GCML-PWK-Neuromorfico-04/releases/latest/download/PINGPONG-GCML.pwk)
(double-click to run, exactly like the main package — see §6)

### What it is

A two-paddle ping-pong game rendered on a WUI canvas. The **left paddle is controlled entirely by
a GCML agent**; the **right paddle is a scripted chaser**. Crucially, the agent contains **no
programmed control rule**: it does not "know" that it should follow the ball. It discovers how its
two motor commands (*up* / *down*) move it in the world, builds a cognitive map of its own
one-dimensional state, and uses that map to imagine and select the action that homes in on the
target.

### How the GCML core maps onto the game

The same four ingredients of the paper reappear, here in a 1-D real-time setting:

- **State encoding (grid-like code).** The paddle's normalized vertical position `y ∈ [0,1]` is
  encoded by `NC = 16` neurons as `s[i] = 1 + cos(k[i]·y + φ[i])`, with wavelengths spanning
  `λ = 1.5 … 6.0`. This is the same positive-cosine population code used for the grid cells of
  Fig. 1 — just in one dimension.
- **Forward model V and inverse model W**, learned **online at every frame** by local rules with a
  Hebbian-trace **decay** (`V += η_V((s'−s) − V)`, `W *= DECAY` then `W[a] += η_W(s'−s)`). Only
  `NA = 2` action neurons — never a third "stay" action, which would silently capture the WTA.
- **Utility → noise → winner-take-all → bootstrapping.** The utility `u = W(s* − s)` is normalized,
  Gaussian noise σ is injected, WTA picks the command, and the *imagined* next state
  `ŝ' = ŝ + V·a` is used to roll out `K` short trajectories (the faint "ghost" paths drawn on the
  canvas) — pure goal-directed imagination, identical in spirit to eq. 16–20.

### The neuromorphic punch-line: instant re-adaptation

Two switches turn the demo into a live stress-test of online local plasticity:

- **`Goal` toggle** — *Intercept* (chase the predicted ball landing point) vs *Avoid* (flee it).
  The goal `s*` is just a synaptic input to the network, so switching it needs **no re-training** —
  exactly the paper's argument that "the problem-solving goal can be communicated to a GCML through
  synaptic input".
- **`Fault` toggle ("COMMANDS INVERTED")** — the motor commands are physically reversed. A hand-coded
  controller would drive the paddle straight into the wall forever. The GCML instead **re-learns the
  inverted body within a few seconds** (the trace decay `DECAY` is what makes forgetting-and-relearning
  fast), and resumes tracking. This is the online, on-chip adaptability that motivates the whole
  paper, shown in real time.

Additional controls (`Learning` on/off, `Show imagination`, noise **σ** slider, samples **K**
slider, `Forget the map`) and live diagnostic panels (intercept/miss counts, learned steps,
direction-correct rate, ‖W‖, per-decision latency, the population-code histogram of `s` vs `s*`,
and the `2 × NC` W-matrix heat-map) let you watch the cognitive map form, degrade and re-form.

> Like the main package, Ping-Pong GCML is a native POWER-KI application: a single ASSEMBLY plus a
> WUI canvas, no external kernels, no GPU, no numeric library — the whole learning agent is 64 real
> weights (`V` and `W`) updated with a handful of local operations per frame, which is precisely the
> kind of minimal, in-memory computation the paper proposes for energy-efficient edge devices.

---

## 5. Package contents

```
NEUROMORFICO-04.pwk      The POWER-KI package (double-click to run)
   ├─ GCML.pka           Main ASSEMBLY (executable code)
   ├─ MainUI.pki         Native GUI
   ├─ manifesto.mnf      Package manifest (declares files & DataSet group)
   ├─ gcml_graph.csv         16×16 adjacency matrix
   ├─ gcml_graph32.csv       32×32 adjacency (Fig. 3a: 32 nodes, 58 edges, degree 2…5)
   ├─ gcml_obstacles.csv     one point obstacle per row: x,y
   ├─ gcml_walls.csv         one wall per row: maze,x1,y1,x2,y2 (four mazes)
   ├─ gcml_silhouettes.csv   flattened 10×10 silhouettes (quick demo)
   ├─ gcml_tiling_test8.csv  8-block silhouettes (100 columns of 0/1)
   └─ gcml_tiling_test6.csv  200 columns: 6-block initial + 2-block goal (partial decomposition)

PINGPONG-GCML.pwk        Companion real-time package (see §4)
PingPong-GCML.mp4        Video demo of the ping-pong online-learning agent

GCML-REPRODUCIBILITY.md  Figure-by-figure reproducibility notes
README.md                This file
MainPage.png             Screenshot
```

Data files are declared in `manifesto.mnf` (`DataSet(GROUP)`) and read from the package via
`PKG_MNFGET` + `PKGPTH`. The single CSV parser `\DataSet\MkTbl` strips CR, splits on LF and drops
trailing non-numeric rows, so both LF and CRLF files are accepted and a trailing empty line is
ignored. **If a file is missing, the program says so in the log and generates the data itself**
with the same rules as `dataset_tiling.py`.

> The real repository stores tiling data in HDF5, which POWER-KI cannot read. `GCML-REPRODUCIBILITY.md`
> §5 contains a few lines of Python to convert the `.h5` into these CSVs, keeping the identical
> action indices (POWER-KI counts from 1, so an imported index is increased by 1).

---

## 6. Installation & execution

It could not be simpler (Windows application):

1. **Download and install POWER-KI** from GitHub — **https://github.com/POWER-KI** — in the
   **Executor** version (to run it) or the **Dev** version (to also open and inspect it).
2. **Copy the `NEUROMORFICO-04.pwk` package** onto your PC.
   ➡️ [Download NEUROMORFICO-04.pwk](https://github.com/POWER-KI/GCML-PWK-Neuromorfico-04/releases/latest/download/NEUROMORFICO-04.pwk)
   🏓 [Download PINGPONG-GCML.pwk](https://github.com/POWER-KI/GCML-PWK-Neuromorfico-04/releases/latest/download/PINGPONG-GCML.pwk)

4. **Double-click** it to run.

The main window `GCML-PWK` opens. Start with **`1. Train grid + W`**, then **`2. Sample trajectory`**.
For the real-time demo, run `PINGPONG-GCML.pwk` and toggle `Fault` to watch the agent re-adapt live.

> Because the app scales all sizes down, training completes in a few seconds and sampling is
> near-instant. If a CSV file is missing you'll simply see a note in the log and the data is
> generated on the fly.

---

## 7. License

**MIT.**

---

## Note

> The **NEUROMORFICO-04** program was built in **POWER-KI** (C) XPLAB using **PWK-AI-WORKBENCH**
> in 21 Builds, starting directly from the Paper — *without the operator understanding its
> contents or knowing how to program* :-D — with the aim of making the theses and algorithms of
> the paper easier to understand, while at the same time further validating the ability of
> PWK-AI-WORKBENCH to generate POWER-KI applications.
>
> Therefore **XPLAB does not guarantee**:
> - that the program works (but it does work);
> - that it correctly implements the algorithms described in the paper;
> - that it is fit for any purpose whatsoever.
>
> **License: MIT**

---

*Paper © The Author(s) 2026 (CC BY 4.0). GCML-PWK / NEUROMORFICO-04 application © 2026 XPLAB —
Research in Automation — Brescia — Italy — EU. Released under the MIT License.*
