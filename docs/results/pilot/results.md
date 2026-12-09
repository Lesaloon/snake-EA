# Pilot results

![Held-out fruit per game by controller and seed](fruit.png)

![Training fitness by controller and generation](fitness.png)

| Controller | Fruit/game by evolution seed (0–4) | Mean fruit | Median training s | Median decision µs |
|---|---|---:|---:|---:|
| A-current | 0.13, 0.13, 0.19, 0.08, 0.14 | 0.134 | 0.35 | 12.38 |
| B-straight | 0.03, 0.08, 0.14, 0.24, 0.04 | 0.106 | 1.21 | 20.20 |
| C-looped | 0.03, 0.04, 0.09, 0.25, 0.04 | 0.090 | 0.86 | 24.78 |
| D-depth-matched | 0.05, 0.04, 0.04, 0.05, 0.04 | 0.044 | 1.12 | 23.31 |

Historical `model.txt`: 19.45 fruit/game.

Paired fruit/game differences (seeds 0–4):
- B-straight minus A-current: -0.10, -0.05, -0.05, +0.16, -0.10
- C-looped minus B-straight: +0.00, -0.04, -0.05, +0.01, +0.00
- C-looped minus D-depth-matched: -0.02, +0.00, +0.05, +0.20, +0.00
