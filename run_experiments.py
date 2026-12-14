# run_experiments.py
# This file plays the agents against each other and saves the results.
#
# Part 1: Win / draw / loss rates over 100 games per matchup
# Part 2: Speed test - nodes and time per move, with and without alpha-beta
#
# Run it with:  python run_experiments.py

import random
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")   # save charts to files instead of opening a window
import matplotlib.pyplot as plt

from game import (create_board, get_valid_moves, drop_piece, check_win,
                  is_draw, PLAYER1, PLAYER2)
import agents


# ---------------- Settings (change these if you want) ----------------
NUM_GAMES = 100              # games per matchup (Part 1)
NUM_GAMES_NO_PRUNING = 10    # games for the slow no-pruning test (Part 2)
DEPTHS = [2, 4, 6]           # minimax search depths to test
NUM_RANDOM_OPENING_MOVES = 2 # random moves at the start of every game
# ---------------------------------------------------------------------


def make_minimax_player(depth, use_pruning=True):
    """
    Every agent must look like: agent(board, piece) -> column.
    minimax_agent also needs a depth, so this wraps it with the depth filled in.
    """
    def player(board, piece):
        return agents.minimax_agent(board, piece, depth, use_pruning)
    return player


def play_game(first_agent, second_agent):
    """
    Play one full game.
    first_agent plays as PLAYER1 (goes first), second_agent plays as PLAYER2.
    Returns PLAYER1 or PLAYER2 for the winner, or 0 for a draw.
    """
    board = create_board()

    # Reviewer fix: start every game with a few random moves.
    # Without this, two agents that always pick the same move
    # would play the exact same game every time.
    piece = PLAYER1
    for _ in range(NUM_RANDOM_OPENING_MOVES):
        col = random.choice(get_valid_moves(board))
        drop_piece(board, col, piece)
        piece = PLAYER2 if piece == PLAYER1 else PLAYER1   # switch turns

    # Now the agents take turns until someone wins or the board is full
    while True:
        if piece == PLAYER1:
            col = first_agent(board, PLAYER1)
        else:
            col = second_agent(board, PLAYER2)

        drop_piece(board, col, piece)

        if check_win(board, piece):
            return piece        # this player just won
        if is_draw(board):
            return 0            # board is full, nobody won

        piece = PLAYER2 if piece == PLAYER1 else PLAYER1   # switch turns


def run_matchup(name_a, agent_a, name_b, agent_b, num_games):
    """
    Play num_games between agent A and agent B.
    They take turns going first so neither one gets an unfair advantage.
    Returns A's wins, draws, and losses.
    """
    wins = draws = losses = 0

    for game_number in range(num_games):
        if game_number % 2 == 0:
            # Even games: A goes first
            winner = play_game(agent_a, agent_b)
            a_piece = PLAYER1
        else:
            # Odd games: B goes first
            winner = play_game(agent_b, agent_a)
            a_piece = PLAYER2

        if winner == 0:
            draws += 1
        elif winner == a_piece:
            wins += 1
        else:
            losses += 1

    print(f"{name_a} vs {name_b}: {wins} wins, {draws} draws, {losses} losses")
    return wins, draws, losses


def average_move_stats():
    """Average nodes and seconds per move from the minimax move log."""
    nodes = [entry[0] for entry in agents.minimax_move_log]
    seconds = [entry[1] for entry in agents.minimax_move_log]
    return np.mean(nodes), np.mean(seconds)


def main():
    # =========================================================
    # PART 1: Win / draw / loss rates
    # =========================================================
    print("PART 1: Win / draw / loss over", NUM_GAMES, "games per matchup\n")

    win_results = []    # rows for win_results.csv
    speed_results = []  # rows for speed_results.csv

    for depth in DEPTHS:
        minimax_player = make_minimax_player(depth, use_pruning=True)
        name = f"Minimax (depth {depth})"

        # Minimax vs Heuristic (the main baseline from the proposal).
        # We also collect the speed stats (with pruning) from these games.
        agents.minimax_move_log.clear()
        w, d, l = run_matchup(name, minimax_player, "Heuristic",
                              agents.heuristic_agent, NUM_GAMES)
        win_results.append([name, "Heuristic", w, d, l])
        avg_nodes, avg_seconds = average_move_stats()
        speed_results.append([depth, "Yes", avg_nodes, avg_seconds])

        # Minimax vs Random (the floor baseline)
        w, d, l = run_matchup(name, minimax_player, "Random",
                              agents.random_agent, NUM_GAMES)
        win_results.append([name, "Random", w, d, l])

    # Heuristic vs Random (shows the heuristic agent beats the floor too)
    w, d, l = run_matchup("Heuristic", agents.heuristic_agent, "Random",
                          agents.random_agent, NUM_GAMES)
    win_results.append(["Heuristic", "Random", w, d, l])

    # =========================================================
    # PART 2: Speed test WITHOUT alpha-beta pruning
    # (With-pruning numbers already came from Part 1.)
    # This is slow at depth 6, so we only play NUM_GAMES_NO_PRUNING games.
    # =========================================================
    print("\nPART 2: Speed test without pruning over",
          NUM_GAMES_NO_PRUNING, "games (this part is slow)\n")

    for depth in DEPTHS:
        agents.minimax_move_log.clear()
        run_matchup(f"Minimax (depth {depth}, no pruning)",
                    make_minimax_player(depth, use_pruning=False),
                    "Heuristic", agents.heuristic_agent, NUM_GAMES_NO_PRUNING)
        avg_nodes, avg_seconds = average_move_stats()
        speed_results.append([depth, "No", avg_nodes, avg_seconds])

    # Sort speed results so each depth shows "Yes" then "No" together
    speed_results.sort(key=lambda row: (row[0], row[1] == "No"))

    # =========================================================
    # Print the tables
    # =========================================================
    print("\nWIN RATES (from the first agent's point of view)")
    print(f"{'Agent':<20}{'Opponent':<12}{'Win %':>7}{'Draw %':>8}{'Loss %':>8}")
    for agent, opponent, w, d, l in win_results:
        total = w + d + l
        print(f"{agent:<20}{opponent:<12}{100*w/total:>7.0f}"
              f"{100*d/total:>8.0f}{100*l/total:>8.0f}")

    print("\nSPEED PER MOVE")
    print(f"{'Depth':<7}{'Pruning':<9}{'Avg nodes':>12}{'Avg seconds':>13}")
    for depth, pruning, nodes, seconds in speed_results:
        print(f"{depth:<7}{pruning:<9}{nodes:>12.0f}{seconds:>13.4f}")

    # =========================================================
    # Save the CSV files
    # =========================================================
    with open("win_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Agent", "Opponent", "Wins", "Draws", "Losses"])
        writer.writerows(win_results)

    with open("speed_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Depth", "Pruning", "Avg nodes per move", "Avg seconds per move"])
        for depth, pruning, nodes, seconds in speed_results:
            writer.writerow([depth, pruning, round(nodes), round(seconds, 4)])

    # =========================================================
    # Chart 1: win rates for every matchup
    # =========================================================
    labels = [f"{agent}\nvs {opponent}" for agent, opponent, _, _, _ in win_results]
    win_pct = [100 * w / (w + d + l) for _, _, w, d, l in win_results]

    plt.figure(figsize=(10, 5))
    plt.bar(labels, win_pct, color="steelblue")
    plt.ylabel("Win rate (%)")
    plt.title(f"Win rate of the first agent ({NUM_GAMES} games each)")
    plt.ylim(0, 100)
    plt.xticks(fontsize=8)
    plt.tight_layout()
    plt.savefig("win_rates.png")
    plt.close()

    # =========================================================
    # Chart 2: nodes and time per move, with vs without pruning
    # =========================================================
    with_nodes = [row[2] for row in speed_results if row[1] == "Yes"]
    without_nodes = [row[2] for row in speed_results if row[1] == "No"]
    with_time = [row[3] for row in speed_results if row[1] == "Yes"]
    without_time = [row[3] for row in speed_results if row[1] == "No"]

    x = np.arange(len(DEPTHS))   # positions for the bars
    bar_width = 0.35

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    left.bar(x - bar_width / 2, with_nodes, bar_width, label="With pruning")
    left.bar(x + bar_width / 2, without_nodes, bar_width, label="Without pruning")
    left.set_yscale("log")   # log scale, because the numbers grow very fast
    left.set_xticks(x, [f"Depth {d}" for d in DEPTHS])
    left.set_ylabel("Avg nodes per move (log scale)")
    left.set_title("Nodes expanded per move")
    left.legend()

    right.bar(x - bar_width / 2, with_time, bar_width, label="With pruning")
    right.bar(x + bar_width / 2, without_time, bar_width, label="Without pruning")
    right.set_yscale("log")
    right.set_xticks(x, [f"Depth {d}" for d in DEPTHS])
    right.set_ylabel("Avg seconds per move (log scale)")
    right.set_title("Time per move")
    right.legend()

    plt.tight_layout()
    plt.savefig("speed.png")
    plt.close()

    print("\nSaved: win_results.csv, speed_results.csv, win_rates.png, speed.png")


# Only run the experiments when this file is run directly
if __name__ == "__main__":
    main()
