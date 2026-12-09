# Skip-pilot results

![Held-out fruit per game by controller and seed](fruit.png)

![Training fitness by controller and generation](fitness.png)

| Controller | Fruit/game by evolution seed (0–4) | Mean fruit | Median training s | Median decision µs |
|---|---|---:|---:|---:|
| B-straight | 0.19, 0.02, 0.10, 0.16, 0.11 | 0.116 | 1.59 | 33.85 |
| C-looped | 0.32, 0.04, 0.16, 0.04, 0.65 | 0.242 | 1.66 | 46.85 |
| D-depth-matched | 0.26, 0.15, 0.13, 0.10, 0.14 | 0.156 | 2.47 | 46.67 |

Historical `model.txt`: 19.45 fruit/game.

Paired fruit/game differences (seeds 0–4):
- C-looped minus B-straight: +0.13, +0.02, +0.06, -0.12, +0.54
- C-looped minus D-depth-matched: +0.06, -0.11, +0.03, -0.06, +0.51
