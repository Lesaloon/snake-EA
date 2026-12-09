"""Optional CUDA population scoring for the 10x10, width-24 experiment."""
from pathlib import Path
import random

import cupy as cp
import numpy as np


_play = cp.RawKernel(Path(__file__).with_name("snake_eval.cu").read_text(),
                     "play", options=("--fmad=false",))


def game_scores(population, seeds):
    net = population[0].nn
    sizes = [layer.size for layer in net.layers]
    if sizes[0] != 8 or sizes[-1] != 4 or any(n != 24 for n in sizes[1:-1]):
        raise ValueError("CUDA evaluation supports the Snake experiment architectures only")
    # Each fruit placement consumes one randrange draw. Its bound depends
    # only on length, so CPU and GPU can use precisely the same game seeds.
    draws = []
    for seed in seeds:
        rng = random.Random(seed)
        draws.append([rng.randrange(count) for count in range(96, 0, -1)])
    genomes = cp.asarray(np.stack([individual.nn.getVector() for individual in population]))
    scores = cp.empty((len(population), len(seeds)), dtype=cp.int32)
    args = (len(seeds), genomes.shape[1], len(sizes)-3, net.middle_passes, net.residual)
    _play((scores.size,), (32,), (genomes, cp.asarray(draws, dtype=cp.int32),
                                  *map(np.int32, args), scores))
    return scores.get()
