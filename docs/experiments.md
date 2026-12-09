# Snake experiment: does looping a hidden layer help?

Can the snake eat more fruit if it processes the same observation a second time before choosing a move? Inspired by [GLM-5.4's layer loop](https://docs.z.ai/guides/llm/glm-5.4#the-loop-architecture), we'll compare four controllers evolved with the existing genetic algorithm.

## Outcome at the 20:30 cutoff

The strongest champion was **one extra straight layer with a skip**, seed 3.
It ate **81.90 fruit/game** and cleared the 10×10 board in **73 of 100**
held-out games. On an additional 100 games (seeds 900000–900099), it scored
**79.78** and cleared **70** boards; the original `model.txt` scored **19.51**
with zero clears on those same games. Replay the [saved champion](results/best-snake.txt)
with `.venv/bin/python main.py --load docs/results/best-snake.txt`.

| With skip: mean fruit per held-out game | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|
| B. One straight middle layer | 23.84 | 81.90 | 27.71 |
| C. Same middle layer twice | 28.78 | 20.29 | 20.51 |
| D. Two independent middle layers | 20.43 | 18.62 | 16.40 |

For the same seeds the plain looped controllers scored **0.27, 0.42, 4.07**.
The skip consistently helped the loop. Repeating the layer was less clear:
C beat B on seed 2 only, but C beat the depth-matched D on all three.
The deadline left an incomplete and speed-selected set (12 of 20 unique plain
runs and 9 of 15 skip runs finished); the original architecture's sole completed
retraining seed is not a representative baseline. [Completed-run data](results/completed-runs.json)
includes individual held-out games; the CPU/GPU duplicate for C seed 4 counts once.

## What we compared

Every controller starts with the same `8 → 24` input layer and ends with the same `24 → 4` action head (same shapes and sigmoid activation; each model evolves its own weights). Only the middle changes. Start with **n = 2 total passes**. Each pass feeds its output into the next, all within one move; no state carries over to the next move.

| Controller | Between input layer and action head | Evolved parameters, including biases | Middle-layer passes per move |
|---|---|---:|---:|
| A. Current model | Nothing: `8 → 24 → 4` as in `main.py` | 316 | 0 |
| B. Straight, one extra layer | One `24 → 24` layer, applied once | 916 | 1 |
| C. Looped | One `24 → 24` layer, applied **n** times with the same weights and biases | 916 | n |
| D. Straight, depth-matched | **n distinct** `24 → 24` layers, each applied once | 316 + 600n | n |

At `n = 2`, C runs `H → H`; D runs `H₁ → H₂`. Both do the same number of matrix operations per move, but D evolves 1,516 parameters. If we later try three passes, D must also get three middle layers.

## How we'll run it

1. Evolve all four from scratch on the same 10×10 board with the existing eight features, action selection, fitness, and `main.py` training budget: population 400, selection 50, crossover 0.8, `mr=2.0`, 1,000 generations, 10 games per individual. Evaluate the saved `model.txt` separately as a historical reference.
2. Use five independent evolution seeds per architecture. Give each controller the same training game seeds at each generation. Use a game-local random generator for fruit placement so thread scheduling in `genetic.py` cannot change which game draws which random numbers.
3. Pick one champion per run using training fitness alone. Play each champion on the same 100 held-out game seeds. Keep these games out of evolution and champion selection.

## What we'll measure

| Metric | How we'll use it |
|---|---|
| **Fruit per held-out game (primary)** | Count `game.score - 4`, since the snake starts at length four. Average over the 100 games for each champion. Report all five run means and the paired differences between architectures, so one lucky run can't hide the others. |
| Learning progress | Plot best and mean training fitness against generation. Keep fitness separate from fruit: the current objective also rewards steps since the last fruit. |
| Cost | Record evolved parameter count, total training wall time on the same machine, and median decision time over the same fixed observations without rendering. Equal generations need not cost equal time. |

## How we'll read the result

- **B vs A:** Does adding a hidden layer help at all?
- **C vs B:** Does another pass help with the **same parameter count**? If C only beats A, we can't credit the loop.
- **C vs D:** At the **same depth per move**, is it better to reuse weights or evolve separate ones? If C matches D across seeds, it achieves similar play with a smaller genome. If D consistently eats more fruit, the independent layers are worth considering despite the larger genome.

## Running and reading the experiment

Run `.venv/bin/python experiment.py` from the repository root (NumPy and Matplotlib required). The runner uses independent worker processes; `--workers` controls how many train concurrently. Each model/seed has its own `fitness.csv`, final `champion.txt`, and `result.json` under `experiments/full/`. Completed runs are reused on restart; interrupted runs restart from generation one. Once all 20 finish, the runner writes `results.md` and `fitness.png` there. Replay a champion with `.venv/bin/python main.py --load <path-to-champion.txt>` (requires Pygame).

**Pilot, 2026-12-09:** `--pilot` ran all four controllers with five seeds each, 40 individuals, five elites, eight generations, and three games per training evaluation. On the same 100 held-out games per champion, mean fruit/game was **0.134 (A), 0.106 (B), 0.090 (C), and 0.044 (D)**. The saved historical model scored **19.45**. All pilot controllers were still near zero, so this checks the measurement pipeline rather than establishing which model to use. See the [seed-level results](results/pilot/results.md) and [training curves](results/pilot/fitness.png). Timings were measured with concurrent training workers.

## Charts

These are archived cutoff snapshots. During training, the live images use the corresponding paths under `experiments/`.

**Full run — training progress.** Each panel is one architecture, with a separate trace for each seed. Blue is the best individual's fitness in that generation; orange is the population average. A line ending early in a snapshot means that run has only logged that many generations. Refresh the snapshot with `.venv/bin/python experiment.py --plot-only`; this reads existing logs without starting training.

![Full experiment training fitness by architecture](results/full/fitness.png)

The `live-charts` tmux window runs `experiment.py --watch-plots`. Whenever any
CPU or GPU seed crosses generation 50, 100, 150, etc., it refreshes that
experiment's chart. Both images keep the same paths; reload a cached preview
to see the latest version.

![Skip-connection experiment training fitness by architecture](results/skip-full/fitness.png)

**Pilot — held-out performance.** Follow one colored line to compare the four controllers at the same evolution seed. The dashed black line averages the five seeds. These are fruit counts, whereas the training chart above uses the genetic algorithm's fitness score.

![Pilot fruit per held-out game by evolution seed](results/pilot/fruit.png)

## Follow-up: keep the board signal through a skip connection

For B, C and D, replace each middle pass `h = sigmoid(W h + b)` with
`h = h + 0.5 * (sigmoid(W h + b) - 0.5)`. The middle layer now adds a
bounded correction (at most 0.25 per hidden value) and the original signal
can reach the action head directly. C still shares weights; D still has two
independent layers. No new parameters or previous-move memory are introduced.

| Controller | Always chose one move at initialization, plain → skip (out of 100) | Eight-generation pilot fruit/game, plain → skip |
|---|---:|---:|
| B. Straight | 92 → 54 | 0.106 → 0.116 |
| C. Looped | 99 → 53 | 0.090 → 0.242 |
| D. Depth-matched | 96 → 37 | 0.044 → 0.156 |

The initialization probe compared the same 100 weight seeds on 347 distinct
feature vectors visited by `model.txt` in games seeded 0–9. It measures
responsiveness, not whether the selected move is good. The [skip pilot](results/skip-pilot/results.md)
used the original pilot budget and seeds. The looped pilot's seed-level
results ranged from 0.04 to 0.65 fruit/game: the early improvement is uneven.

![Held-out fruit by evolution seed in the skip pilot](results/skip-pilot/fruit.png)

The full follow-up (`experiment.py --skip`) runs 15 jobs: five seeds each
for B, C and D, with the original 1,000-generation budget. Compare each
against its **own** plain counterpart at the same seed. A gain in training
fitness alone isn't a breakthrough: look for higher held-out fruit across
seeds, then compare against A. If the skip variants are still improving late,
a longer matched-budget experiment can distinguish a late breakthrough from
a persistent plateau. Full outputs go under `experiments/skip-full/`.

### GPU-assisted training

![CPU and GPU-assisted generations per minute](results/training-speed.png)

The speed chart samples the live logs about every 30 seconds. The upper panel
shows how many generations all CPU or GPU-assisted workers produce per minute;
the lower panel divides by the number of active runs on that backend during
the sample. This includes evolution as well as game evaluation. Faster runs
may also have shorter games, so compare like architectures and fitness levels
before interpreting the gap as a hardware speedup.

**Matched end-to-end timing:** six generations of the skip-loop model with
80 controllers, 10 elites and 10 games per evaluation took **55.33 s on CPU
and 1.94 s with CUDA** (28.5×). Both began with the same trained seed-4
champion, evolution seed 123, and game seeds starting at 700000; both returned
identical fitness traces and champion weights. The CUDA kernel was warm and
other training jobs were running. This short measurement includes breeding
and final population evaluation; it is not a forecast for every seed.

![CPU vs GPU share of planned generations](results/device-progress.png)

Blue counts CPU-evaluated generations, teal counts GPU-evaluated generations,
and gray shows the remaining budget. Each model/seed counts once. The bars
show work completed, not relative device speed: the CPU workers started earlier.

![GPU runs: generations logged out of 1,000](results/gpu-progress.png)

Each teal bar is one GPU run. The label identifies the plain or skip experiment,
controller, and seed. The bar measures generations logged, not GPU utilization
or estimated time remaining. Completed runs stay visible.

The RTX 4070 SUPER assists unfinished experiments with `experiment.py --gpu-queue --workers 3`
(optional dependency: `cupy-cuda13x` with CUDA 13). Each CUDA block plays one complete
10×10 game. Evolution, held-out testing, and decision-time measurements still use the CPU.
GPU workers start queued seeds in `gpu-work/`; finished runs move into the usual results
directory if the CPU runner has not already claimed them. See `evaluation_device` in
`result.json` (older results are CPU). Compare training times within the same backend;
the held-out scores use the same evaluator on both.

On this machine, scoring 400 freshly initialized skip-loop controllers on 10 games each
took **1.21 s on one CPU worker versus 0.011 s on CUDA** after kernel compilation.
This measures evaluation only. The CUDA evaluator matched the CPU's per-game scores
on 1,344 test cases across all seven variants, and a seeded eight-generation skip-loop
pilot reproduced the CPU fitness trace and champion weights.
