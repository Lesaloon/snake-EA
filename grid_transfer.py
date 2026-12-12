"""Compare one frozen Snake model across square board sizes."""
import argparse
import random
from statistics import mean, median

import numpy as np

from NN_numpy import NeuralNet
from snake import Game


def play(net, size, seed):
    game = Game(size, size, random.Random(seed))
    initial_length = game.score
    while game.enCours:
        game.direction = int(np.argmax(net.compute(game.getFeatures(net.normalized_distance))))
        game.refresh()
    return game.score - initial_length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model.txt")
    parser.add_argument("--sizes", nargs="+", type=int, default=[10, 15, 100])
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0, help="first game seed")
    args = parser.parse_args()
    if args.games < 1 or min(args.sizes) < 8:
        parser.error("use at least one game and board sizes >= 8 to fit the starting snake")

    net = NeuralNet([])
    net.load(args.model)
    seeds = range(args.seed, args.seed + args.games)
    print(f"{args.model}: {args.games} games per size, seeds {seeds[0]}–{seeds[-1]}")
    print("Board       Mean fruit   Median   Best   Ate any   Mean % of available cells gained")
    for size in args.sizes:
        fruit = [play(net, size, seed) for seed in seeds]
        available = size * size - 4
        print(f"{size}x{size:<7} {mean(fruit):10.2f} {median(fruit):8g} {max(fruit):6} "
              f"{mean(value > 0 for value in fruit):9.1%} {mean(fruit) / available:15.2%}",
              flush=True)


if __name__ == "__main__":
    main()
