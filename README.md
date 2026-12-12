# Snake AI – Genetic Algorithm + Neural Network

This project trains a Snake-playing agent using a simple neural network evolved with a genetic algorithm (no backprop, just evolution).

**[Watch the 100×100 replay (48 seconds)](docs/results/grid-transfer-100.mp4)** — the generation-500 model plays a complete game after training only on 10×10. The bright tip is the head; the coral ring marks the fruit. This is seed 0: **171 fruit in 22,066 moves**, shown in time-lapse.

## Experiments

| Experiment | What we learned | Captioned video |
|---|---|---|
| Original 10×10 controller | A network with one 24-neuron hidden layer learned to collect fruit. Its saved weights averaged **18.43 fruit/game** on 10×10 but only **0.53** on 15×15 across the same 30 seeds. | [Training and first transfer test](docs/results/baseline.mp4) |
| Deeper networks and repeated layers | We compared the original network, one extra layer, the same layer applied twice, and two independent layers. All four averaged under 0.14 fruit/game in the eight-generation pilot. Only 12 of 20 full runs finished by the cutoff, so there’s no clear depth winner. | [Four architectures compared](docs/results/architecture.mp4) |
| Skip connections | Letting a layer add a correction to its input improved the looped model on all three matched full-run seeds. The standout was a **straight** layer with a skip: one champion cleared 10×10 in **73 of 100 games**. Nine of 15 full runs finished. | [What changed with a skip](docs/results/skip.mp4) |
| Directional inputs and attention | After a short pilot, five full training seeds averaged **25.01** fruit/game for the original architecture, **45.43** with learned attention over directions, and **50.38** with the directional cues fed directly to the network. Attention beat the direct-input model on two of five seeds. | [How the snake chooses a direction](docs/results/directional.mp4) |
| CPU vs. GPU training | Six matched generations took **55.33 s on CPU** and **1.94 s with CUDA** (28.5× faster in this warm-kernel benchmark). The fitness traces and final weights matched. | [What the GPU accelerated](docs/results/gpu-timing.mp4) |
| Transfer to larger grids | We changed forward wall distance from a cell count to a fraction between 0 and 1, then continued training on 10×10. On 100×100, mean fruit/game rose from **0** with the original model to **19.03** at generation 200 and **119.97** at generation 500. | [100×100 gameplay and explanation](docs/results/grid-transfer-100.mp4) |

**Grid-transfer results:** mean fruit per game, using the same 30 evaluation seeds (0–29) for every checkpoint and board size.

| Checkpoint | 10×10 | 15×15 | 100×100 |
|---|---:|---:|---:|
| `model.txt` (raw wall distance) | 18.43 | 0.53 | 0.00 |
| `model_normalized.txt` (200 generations) | 16.63 | 25.13 | 19.03 |
| `model_normalized_500.txt` (500 generations) | 18.90 | 28.33 | 119.97 |

Reproduce the last row with `python grid_transfer.py --model model_normalized_500.txt`. See the [experiment notes](docs/experiments.md) for the architecture diagrams in table form, seed-level results, and timing methodology.

## Quick Demo

**Iteration 50 (early training)**
![Iteration 50](/docs/iter50.gif)

**Iteration 350 (after first breakthrough)**
![Iteration 350](/docs/iter350.gif)

**Iteration 480 (after second breakthrough)**
![Iteration 480](/docs/iter480.gif)

**Training Progress**

![Training chart](/docs/training_chart.png)

### explanation of the chart

We can see that initially the best score was stagnant / slightly increasing, meaning the snakes were not learning much as they were hitting walls quickly (see iteration 50 gif).
Around iteration 150 we see a first breakthrough where the best score jumps significantly (from 13 to 150), indicating that the snakes have learned to survive longer and navigate the grid more effectively (see iteration 350 gif).
Then we can identify a second breakthrough around iteration 380 where the best score increases again (from 150 to 261), showing further improvement in the snakes' ability to play the game (see iteration 480 gif).

We do not see any other significant breakthroughs after iteration 400, suggesting that the snakes have reached a plateau in their learning curve. This indicates that while they have improved their gameplay, further enhancements may require changes in the training approach or model architecture.

The snakes' performance is i believe limited by the simplicity of the neural network and the input features provided to it.
Currently the features are quite basic ( is there an obstacle in each direction, is the food on top/below/left/right, and the direction the snake is moving). More complex features or a larger network might help improve performance further.

Features that i believe could help:

- Distance to food in each direction
- The length of the snake
- More hidden layers / neurons in the neural network

We could also experiment with a "memory" mechanism, allowing the snake to remember past states or actions, which could help it make better decisions like avoiding its own tail.

This could also be achieved by having a CNN that for input has the entire grid state (for each cell: empty, food, snake body, snake head) instead of just a few features.
But this method would prevent the model to generalize to different grid sizes.
To keep generalization we could change the game to move the snake to the other side of the grid when it goes out of bounds instead of ending the game.
But a better solution would be to have the CNN with a fixed input size (e.g.: 10x10 grid around the snake head) and have the snake always in the center of the input grid.
This would alow generalization to different grid sizes while still providing the model with a full view of the snake's immediate surroundings.

## What It Does

- Plays the classic Snake game on a small grid.
- Uses a tiny neural network to decide the next move.
- Learns by evolving many snakes over generations (selection, crossover, mutation).
- Saves the best model to `model.txt` so you can replay it later.

## Main Files

- `main.py` – Run training and/or play with the best model.
- `genetic.py` – Genetic algorithm (population, selection, evolution).
- `NN_numpy.py` – Very small neural net implementation (NumPy only).
- `snake.py` – Game rules and state.
- `vue.py` – Pygame window to visualize the snake.

## How to Run

Requirements:

- Python 3.10+
- `numpy`, `pygame`

Install deps:

```bash
pip install numpy pygame
```

Train from scratch (and then watch the agent):

```bash
python main.py
```

If a trained model (`model.txt`) already exists and you just want to watch it play:

```bash
python main.py --load model.txt
```

## Notes

- Training can take a while (many games are simulated).
- You can tweak population size, number of generations, and mutation rate directly in the code to trade off speed vs. performance.

Feel free to fork, tweak, and experiment.
