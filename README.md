# Connect Four AI Agents

**Sarah Svitlik · CSCI 6660 Artificial Intelligence · Term Project**

This project compares a search-based agent (minimax with alpha-beta pruning) to a simple rule-based (heuristic) agent at playing Connect Four. A random agent is included as a floor baseline.

Video demo: https://youtu.be/g4iofyFJY74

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

The games are random, so the numbers will be a little different each run.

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

### Speed per move

| Depth | Pruning | Avg nodes | Avg seconds |
|---|---|---|---|
| 2 | Yes | 43 | 0.0015 |
| 2 | No | 41 | 0.0014 |
| 4 | Yes | 570 | 0.018 |
| 4 | No | 1,672 | 0.056 |
| 6 | Yes | 6,027 | 0.18 |
| 6 | No | 71,328 | 2.51 |

### What the results show

- Minimax beat the heuristic agent in 96–98% of games at every depth, and beat the random agent every time.
- The heuristic agent beat the random agent 96% of the time, so both agents are clearly better than random play.
- Alpha-beta pruning makes a big difference as the depth grows. At depth 6 it looked at about 12 times fewer nodes and was about 14 times faster. Pruning does not change which move minimax picks, only how fast it finds it.
- At depth 2 pruning barely helps, because there are very few branches to cut. The small difference there comes from the two tests playing different games.

## AI techniques in the code

| Technique | Where it is in the code |
|---|---|
| Depth-limited minimax search | `minimax()` in `agents.py` |
| Alpha-beta pruning | the `alpha` / `beta` checks inside `minimax()`, turned on or off with `use_pruning` |
| Evaluation function (center control, 2- and 3-in-a-row threats) | `score_board()` and `score_window()` in `agents.py` |
| Move ordering (center columns first, so pruning cuts more) | `order_moves()` in `agents.py` |
| Rule-based heuristic agent | `heuristic_agent()` in `agents.py` |
| Random tie-breaking between equally good moves | `minimax_agent()` and `heuristic_agent()` in `agents.py` |

## Limitations

- The heuristic agent turned out to be a weak opponent, so minimax won close to 100% of games at every depth. This made it hard to see a difference between depths 2, 4 and 6.
- The no-pruning speed test only used 10 games per depth because it is slow.
- Everything is written in plain Python, so searching deeper than depth 6 would get slow.
- The games are random, so the results change slightly each run.

## Credits

- [NumPy](https://numpy.org/) for the game board and averaging results
- [Matplotlib](https://matplotlib.org/) for the charts
- The board evaluation weights follow the approach from Keith Galli's Connect Four AI tutorial: https://github.com/KeithGalli/Connect4-Python
