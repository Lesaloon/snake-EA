"""Headless four-way Snake comparison. Run from the repository root."""
import argparse
import csv
import json
import random
import shutil
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean, median
from time import perf_counter, perf_counter_ns, sleep

import numpy as np

from genetic import optimize
from NN_numpy import NeuralNet
from snake import Game


MODELS = {
    "A-current": ([8, 24, 4], 1),
    "B-straight": ([8, 24, 24, 4], 1),
    "C-looped": ([8, 24, 24, 4], 2),
    "D-depth-matched": ([8, 24, 24, 24, 4], 1),
}
ATTENTION_MODELS = {
    "A-current": MODELS["A-current"],
    "Directional-attention": ([12, 24, 4], 1),
    "Directional-dense": ([20, 16, 4], 1),
}
ENCODERS = {"Directional-attention": "attention", "Directional-dense": "directions"}


def assess(net):
    fruit = []
    for seed in range(100):
        game = Game(10, 10, random.Random(seed))
        while game.enCours:
            game.direction = int(np.argmax(net.compute(game.getFeatures(net.normalized_distance))))
            game.refresh()
        fruit.append(game.score - 4)

    observations = [Game(10, 10, random.Random(i)).getFeatures(net.normalized_distance)
                    for i in range(100)]
    times = []
    for _ in range(21):
        start = perf_counter_ns()
        for obs in observations:
            np.argmax(net.compute(obs))
        times.append((perf_counter_ns() - start) / len(observations) / 1000)
    return dict(fruit=fruit, mean_fruit=mean(fruit), decision_us=median(times),
                parameters=len(net.getVector()))


def run(job, gpu=False):
    root, name, seed, pilot, residual = job
    directory = root / f"{name}-{seed}"
    directory.mkdir(exist_ok=True)
    result = directory / "result.json"
    if result.exists():
        return json.loads(result.read_text())
    if gpu and root.name.startswith("attention-gpu-"):
        cpu_dir = root.with_name(root.name.replace("attention-gpu-", "attention-", 1)) / directory.name
        if (cpu_dir / "result.json").is_file():
            for filename in ("fitness.csv", "champion.txt", "result.json"):
                shutil.copyfile(cpu_dir / filename, directory / filename)
            return json.loads(result.read_text())
    random.seed(seed)
    population, selection, generations, games = (40, 5, 8, 3) if pilot else (400, 50, 1000, 10)
    arch, passes = (ATTENTION_MODELS if name in ATTENTION_MODELS else MODELS)[name]
    with (directory / "fitness.csv").open("w", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(["generation", "best", "mean"])
        start = perf_counter()
        net = optimize(population, selection, 0.8, 2.0, arch,
                       {"nbGames": games, "height": 10, "width": 10}, generations,
                       middle_passes=passes, experiment_log=lambda *row: writer.writerow(row),
                       game_seed_base=100000 * (seed + 1), residual=residual, gpu=gpu,
                       encoder=ENCODERS.get(name, "raw"))
        seconds = perf_counter() - start
    net.save(directory / "champion.txt")
    record = dict(model=name, seed=seed, residual=residual,
                  evaluation_device="cuda" if gpu else "cpu", training_seconds=seconds, **assess(net))
    temporary = result.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(result)
    return record


def help_gpu_queue(job):
    """Supply a finished seed to a live CPU runner without touching its active logs."""
    root, name, seed, pilot, residual = job
    target = root / f"{name}-{seed}"
    if target.exists():
        return
    staging = root / "gpu-work"
    staging.mkdir(exist_ok=True)
    print(f"GPU training {root.name}/{target.name}", flush=True)
    run((staging, name, seed, pilot, residual), gpu=True)
    source = staging / target.name
    # A CPU worker may have claimed this seed while the GPU trained. A
    # populated directory cannot be replaced by rename on Linux.
    if not target.exists():
        try:
            source.rename(target)
            print(f"GPU delivered {target}", flush=True)
            return
        except OSError:
            if not target.exists():
                raise
    print(f"CPU already started {target}; GPU copy retained in {source}", flush=True)


def fitness_logs(root):
    paths = {p.parent.name: p for p in (root / "gpu-work").glob("*/fitness.csv")}
    paths.update({p.parent.name: p for p in root.glob("*/fitness.csv")})
    return paths


def plot_device_progress():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels, generations = [], []
    totals = []
    for group in ("full", "skip-full"):
        root = Path("experiments") / group
        by_run = {}
        gpu_runs = {}
        # A published run takes precedence over a duplicate in gpu-work.
        staged = sorted((root / "gpu-work").glob("*/fitness.csv"))
        for path in staged + sorted(root.glob("*/fitness.csv")):
            run = path.parent.name
            gpu = path.parent.parent.name == "gpu-work"
            try:
                rows = path.read_bytes().split(b"\n")
            except FileNotFoundError:  # Published between the directory scan and read.
                path = root / run / "fitness.csv"
                rows = path.read_bytes().split(b"\n")
            result = path.with_name("result.json")
            if not gpu and result.exists():
                gpu = json.loads(result.read_text()).get("evaluation_device") == "cuda"
            count = int(rows[-2].split(b",", 1)[0]) if len(rows) >= 3 else 0
            by_run[run] = (gpu, count)
            if gpu:
                gpu_runs[run] = count
        totals.append([sum(n for gpu, n in by_run.values() if gpu == device)
                       for device in (False, True)])
        for run, count in sorted(gpu_runs.items()):
            generations.append(count)
            model, seed = run.rsplit("-", 1)
            labels.append(f"{'Skip' if group == 'skip-full' else 'Plain'} · {model} · seed {seed}")
    fig, ax = plt.subplots(figsize=(9, max(2.5, 1.5 + .4 * len(labels))), layout="constrained")
    ax.barh(labels, [1000] * len(labels), color="#e5e9ef")
    bars = ax.barh(labels, generations, color="#008678")
    for bar, count in zip(bars, generations):
        ax.text(1015, bar.get_y() + bar.get_height()/2, f"{count:,} / 1,000",
                va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(title="GPU training progress by run", xlabel="Generations logged", xlim=(0, 1220),
           xticks=[0, 250, 500, 750, 1000])
    ax.xaxis.set_major_formatter(PercentFormatter(1000, decimals=0))
    with TemporaryDirectory(dir="experiments") as staging:
        image = Path(staging) / "gpu-progress.png"
        fig.savefig(image, dpi=150)
        image.replace("experiments/gpu-progress.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    for y, ((cpu, gpu), budget) in enumerate(zip(totals, (20000, 15000))):
        left = 0
        for count, label, color in [(cpu, "CPU", "#3869a4"), (gpu, "GPU", "#008678"),
                                    (budget-cpu-gpu, "Remaining", "#e5e9ef")]:
            ax.barh(y, count/budget, left=left, height=.42, color=color,
                    label=label if y == 0 else None)
            left += count/budget
        ax.text(0, y+.33, f"CPU {cpu:,}   ·   GPU {gpu:,}   ·   {(cpu+gpu)/budget:.1%} of {budget:,} generations")
    ax.set(yticks=[0, 1], yticklabels=["Plain", "Skip"], xlim=(0, 1), ylim=(1.65, -.55),
           title="CPU vs GPU contribution to planned training")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncols=3, frameon=False)
    with TemporaryDirectory(dir="experiments") as staging:
        image = Path(staging) / "device-progress.png"
        fig.savefig(image, dpi=150)
        image.replace("experiments/device-progress.png")
    plt.close(fig)


def watch_fitness():
    from training_speed import SpeedMonitor
    speed = SpeedMonitor()
    milestones = {}
    pending = {Path("experiments/full"), Path("experiments/skip-full")}
    while pending:
        refreshed = False
        for root in sorted(pending):
            current = {}
            for name, path in fitness_logs(root).items():
                try:
                    rows = path.read_bytes().split(b"\n")
                except FileNotFoundError:  # Moving a finished GPU job.
                    continue
                if len(rows) >= 3:
                    generation = int(rows[-2].split(b",", 1)[0])
                    current[name] = generation // 50
            finished = (root / "results.md").exists()
            previous = milestones.get(root, {})
            if finished or (current and root not in milestones) or any(
                value > previous.get(name, 0) for name, value in current.items()
            ):
                plot_fitness(root)
                refreshed = True
                milestones[root] = current
                print(f"Updated {root / 'fitness.png'}", flush=True)
            if finished:
                pending.remove(root)
        if refreshed:
            plot_device_progress()
        speed.update(final=not pending)
        if pending:
            sleep(5)


def plot_fitness(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6),
                               layout="constrained")
    logs = fitness_logs(root)
    models = ATTENTION_MODELS if root.name.startswith("attention-") else MODELS
    for ax in list(panels.flat)[len(models):]:
        ax.set_visible(False)
    for name, ax in zip(models, panels.flat):
        if root.name.startswith("skip-") and name == "A-current":
            ax.set_visible(False)
            continue
        ax.set_title(name)
        for key, path in sorted(logs.items()):
            if not key.startswith(name + "-"):
                continue
            try:
                stream = path.open()
            except FileNotFoundError:  # GPU job was published after the directory scan.
                stream = (root / key / "fitness.csv").open()
            with stream:
                # Only read complete rows when snapshotting an active run.
                data = [row for row in stream.readlines()[1:] if row.endswith("\n")]
            if not data:
                continue
            generation, best, average = np.loadtxt(data, delimiter=",", ndmin=2).T
            ax.plot(generation, best, color="#245aa5", alpha=.55, linewidth=1)
            ax.plot(generation, average, color="#d15b15", alpha=.65, linewidth=1)
        ax.grid(alpha=.2)
    fig.suptitle(f"{root.name.capitalize()} training fitness · one trace per evolution seed")
    fig.supxlabel("Generation")
    fig.supylabel("Training fitness")
    from matplotlib.lines import Line2D
    next(ax for ax in panels.flat if ax.get_visible()).legend(handles=[Line2D([], [], color="#245aa5", label="Best individual"),
                                   Line2D([], [], color="#d15b15", label="Population mean")])
    with TemporaryDirectory(dir=root) as staging:
        try:
            image = Path(staging) / "fitness.png"
            fig.savefig(image, dpi=150)
            image.replace(root / "fitness.png")
        finally:
            plt.close(fig)


def report(root, records, historical):
    plot_fitness(root)
    import matplotlib.pyplot as plt

    lines = [f"# {root.name.capitalize()} results", "",
             "![Held-out fruit per game by controller and seed](fruit.png)", "",
             "![Training fitness by controller and generation](fitness.png)", "",
             "| Controller | Fruit/game by evolution seed (0–4) | Mean fruit | Median training s | Median decision µs |",
             "|---|---|---:|---:|---:|"]
    scores = {}
    for name in (ATTENTION_MODELS if root.name.startswith("attention-") else MODELS):
        rows = sorted((r for r in records if r["model"] == name), key=lambda r: r["seed"])
        if not rows:
            continue
        scores[name] = [r["mean_fruit"] for r in rows]
        values = ", ".join(f"{v:.2f}" for v in scores[name])
        lines.append(f"| {name} | {values} | {mean(scores[name]):.3f} | "
                     f"{median(r['training_seconds'] for r in rows):.2f} | "
                     f"{median(r['decision_us'] for r in rows):.2f} |")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for seed, paired in enumerate(zip(*scores.values())):
        ax.plot(list(scores), paired, marker="o", linewidth=1, alpha=.7, label=f"Seed {seed}")
    ax.plot(list(scores), [mean(values) for values in scores.values()],
            color="black", marker="D", linewidth=2, linestyle="--", label="Mean")
    ax.set(title=f"{root.name.capitalize()} champions · 100 held-out games each",
           ylabel="Mean fruit per game", ylim=(0, None))
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(root / "fruit.png", dpi=150)
    plt.close(fig)
    lines += ["", f"Historical `model.txt`: {historical['mean_fruit']:.2f} fruit/game.",
              "", "Paired fruit/game differences (seeds 0–4):"]
    for left, right in [("B-straight", "A-current"), ("C-looped", "B-straight"),
                        ("C-looped", "D-depth-matched"),
                        ("Directional-attention", "Directional-dense"),
                        ("Directional-attention", "A-current")]:
        if right not in scores or left not in scores:
            continue
        values = [a-b for a, b in zip(scores[left], scores[right])]
        lines.append(f"- {left} minus {right}: " + ", ".join(f"{v:+.2f}" for v in values))
    (root / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--attention", action="store_true",
                        help="Compare directional attention, dense directional inputs and baseline")
    parser.add_argument("--gpu", action="store_true", help="Run population evaluation on CUDA")
    parser.add_argument("--skip", action="store_true", help="Test skips on the three deeper networks")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpu-queue", action="store_true",
                        help="Assist active full CPU runs by training pending seeds on CUDA")
    parser.add_argument("--plot-only", action="store_true",
                         help="Plot existing fitness logs and, if complete, held-out results")
    parser.add_argument("--watch-plots", action="store_true",
                        help="Refresh both training charts every 50 generations per seed")
    args = parser.parse_args()
    if args.attention and (args.gpu_queue or args.skip or args.watch_plots):
        parser.error("--attention is incompatible with --gpu-queue, --skip and --watch-plots")
    if args.gpu and not args.attention:
        parser.error("--gpu requires --attention; use --gpu-queue for the depth experiments")
    if args.watch_plots:
        watch_fitness()
        raise SystemExit
    if args.gpu_queue:
        jobs = []
        for seed in reversed(range(5)):
            for residual in [True, False]:
                root = Path("experiments") / ("skip-full" if residual else "full")
                if not root.is_dir():
                    continue
                for name in MODELS:
                    if not residual or name != "A-current":
                        jobs.append((root, name, seed, False, residual))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(help_gpu_queue, jobs))
        raise SystemExit
    models = [name for name in (ATTENTION_MODELS if args.attention else MODELS)
              if not args.skip or name != "A-current"]
    prefix = "attention-" if args.attention else "skip-" if args.skip else ""
    if args.gpu:
        prefix += "gpu-"
    root = Path("experiments") / (prefix + ("pilot" if args.pilot else "full"))
    if args.plot_only:
        records = [json.loads(p.read_text()) for p in root.glob("*/result.json")]
        if len(records) == 5 * len(models):
            report(root, records, json.loads((root / "historical.json").read_text()))
        else:
            plot_fitness(root)
        raise SystemExit
    root.mkdir(exist_ok=True, parents=True)
    saved = NeuralNet([8, 24, 4])
    saved.load("model.txt")
    historical = assess(saved)
    (root / "historical.json").write_text(json.dumps(historical))
    jobs = [(root, name, seed, args.pilot, args.skip) for seed in range(5) for name in models]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(partial(run, gpu=args.gpu), jobs))
    report(root, records, historical)
