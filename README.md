# Connect Four AI Agents

**Sarah Svitlik · CSCI 6660 Artificial Intelligence · Term Project**

This project compares a search-based agent (minimax with alpha-beta pruning) to a simple rule-based (heuristic) agent at playing Connect Four. A random agent is included as a floor baseline.

## Files

| File | What it does |
|---|---|
| `game.py` | The 6x7 board and the rules: legal moves, dropping pieces, win checks and draws |
| `agents.py` | The three agents: random, heuristic and minimax with alpha-beta pruning |
| `run_experiments.py` | Plays the games, prints the results, and saves the CSV files and charts |

## The agents

- **Random:** picks any legal column.
- **Heuristic:** wins if it can, blocks the opponent if needed, and otherwise plays closest to the center.
- **Minimax:** looks ahead 2, 4 or 6 moves. When it can't see the end of the game, it scores the board on center control and 2- and 3-in-a-row threats. Alpha-beta pruning can be switched on or off.

## How the testing works

- 100 games per matchup, and the agents take turns going first.
- Every game starts with 2 random moves, and an agent picks randomly between equally good moves. Without this, the agents would play the same game over and over.
- For the speed test, minimax records the average nodes expanded and time per move at each depth, with and without pruning. Without pruning it is slow, so that part uses 10 games.

## How to run

```
pip install numpy matplotlib
python run_experiments.py
```

It takes about 10 minutes. The games are random, so the numbers will be a little different each run.

Output files: `win_results.csv`, `speed_results.csv`, `win_rates.png`, `speed.png`

## Results

### Win rates (100 games each)

| Agent | Opponent | Win % | Draw % | Loss % |
|---|---|---|---|---|
| Minimax (depth 2) | Heuristic | 96 | 1 | 3 |
| Minimax (depth 4) | Heuristic | 98 | 1 | 1 |
| Minimax (depth 6) | Heuristic | 98 | 0 | 2 |
| Minimax (depth 2) | Random | 100 | 0 | 0 |
| Minimax (depth 4) | Random | 100 | 0 | 0 |
| Minimax (depth 6) | Random | 100 | 0 | 0 |
| Heuristic | Random | 96 | 0 | 4 |

![Win rates](win_rates.png)

### Speed per move

| Depth | Pruning | Avg nodes | Avg seconds |
|---|---|---|---|
| 2 | Yes | 43 | 0.0015 |
| 2 | No | 41 | 0.0014 |
| 4 | Yes | 570 | 0.018 |
| 4 | No | 1,672 | 0.056 |
| 6 | Yes | 6,027 | 0.18 |
| 6 | No | 71,328 | 2.51 |

![Speed](speed.png)

### What the results show

- Minimax beat the heuristic agent in 96–98% of games at every depth, and beat the random agent every time.
- The heuristic agent beat the random agent 96% of the time, so both agents are clearly better than random play.
- Alpha-beta pruning makes a big difference as the depth grows. At depth 6 it looked at about 12 times fewer nodes and was about 14 times faster. Pruning does not change which move minimax picks, only how fast it finds it.
- At depth 2 pruning barely helps, because there are very few branches to cut. The small difference there comes from the two tests playing different games.
