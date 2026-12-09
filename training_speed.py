"""Measure live CPU and CUDA training throughput from the generation logs."""
import csv
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time


def snapshot():
    counts = {}
    for group in ("full", "skip-full"):
        root = Path("experiments") / group
        for folder in (root / "gpu-work", root):
            for path in folder.glob("*/fitness.csv"):
                try:
                    lines = path.read_bytes().split(b"\n")
                except FileNotFoundError:
                    continue  # Finished CUDA run moving into its published directory.
                device = "cuda" if folder != root else "cpu"
                result = path.with_name("result.json")
                if folder == root and result.exists():
                    device = json.loads(result.read_text()).get("evaluation_device", "cpu")
                count = int(lines[-2].split(b",", 1)[0]) if len(lines) >= 3 else 0
                counts[group, path.parent.name, device] = count
    return counts


class SpeedMonitor:
    def __init__(self):
        self.previous = snapshot()
        self.start = time.monotonic()
        self.history = Path("experiments/training-speed.csv")

    def update(self, final=False):
        now = time.monotonic()
        elapsed = now - self.start
        if elapsed < 30 and not final:
            return
        counts = snapshot()
        row = [time.time()]
        for device in ("cpu", "cuda"):
            active = [key for key in counts if key[-1] == device and self.previous.get(key, 0) < 1000]
            advanced = sum(max(0, counts[key] - self.previous.get(key, 0)) for key in active)
            rate = advanced * 60 / elapsed
            row.extend((rate, len(active)))
        new = not self.history.exists()
        with self.history.open("a", newline="") as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(("timestamp", "cpu_rate", "cpu_runs", "cuda_rate", "cuda_runs"))
            writer.writerow(row)
        self.previous, self.start = counts, now
        self.plot()

    def plot(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.dates as dates
        import matplotlib.pyplot as plt

        with self.history.open() as stream:
            rows = list(csv.DictReader(stream))[-120:]
        times = [datetime.fromtimestamp(float(row["timestamp"])) for row in rows]
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout="constrained")
        for device, label, color in [("cpu", "CPU", "#3869a4"), ("cuda", "GPU-assisted", "#008678")]:
            rates = [float(row[f"{device}_rate"]) for row in rows]
            workers = [int(row[f"{device}_runs"]) for row in rows]
            per_run = [rate/n if n else float("nan") for rate, n in zip(rates, workers)]
            axes[0].plot(times, rates, ".-", color=color,
                         label=f"{label}: {rates[-1]:.1f} gen/min ({workers[-1]} runs)")
            axes[1].plot(times, per_run, ".-", color=color, label=label)
        for ax, title in zip(axes, ("All active runs combined", "Average per active run")):
            ax.set(title=title, ylabel="Generations / minute", ylim=(0, None))
            ax.grid(alpha=.2)
            ax.legend()
        axes[1].xaxis.set_major_formatter(dates.DateFormatter("%H:%M:%S"))
        axes[1].set_xlabel("Local time")
        with TemporaryDirectory(dir="experiments") as temp:
            output = Path(temp) / "training-speed.png"
            fig.savefig(output, dpi=150)
            output.replace("experiments/training-speed.png")
        plt.close(fig)
