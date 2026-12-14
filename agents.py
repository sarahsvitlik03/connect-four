# agents.py
# This file holds the three Connect Four players (agents):
#   1. random_agent    - picks any legal move (the weak "floor" baseline)
#   2. heuristic_agent - simple rules: win, block, prefer the center
#   3. minimax_agent   - searches ahead with minimax (+ alpha-beta pruning)
#
# Every agent works the same way: you give it the board and its piece
# (1 or 2), and it gives back the column it wants to play.

import random
import time
import math

from game import (ROWS, COLS, EMPTY, get_valid_moves, drop_piece,
                  check_win, is_draw, other_piece)


# ---------------------------------------------------------------
# These two variables are used to measure how hard minimax works.
# ---------------------------------------------------------------

# Counts how many board positions (nodes) minimax looks at.
# It goes back to 0 at the start of every minimax move.
node_count = 0

# Every time minimax_agent makes a move, we save (nodes, seconds) here.
# run_experiments.py reads this list to get the averages per move.
minimax_move_log = []


# ===============================================================
# 1. RANDOM AGENT
# ===============================================================

def random_agent(board, piece):
    """Pick any legal column at random. This is the floor baseline."""
    return random.choice(get_valid_moves(board))


# ===============================================================
# 2. HEURISTIC AGENT
# ===============================================================

def is_winning_move(board, col, piece):
    """Check if dropping a piece in this column would win the game."""
    test_board = board.copy()          # copy so we don't change the real board
    drop_piece(test_board, col, piece)
    return check_win(test_board, piece)


def heuristic_agent(board, piece):
    """
    Simple rule-based agent:
      Rule 1: If I can win right now, do it.
      Rule 2: If the opponent could win next turn, block them.
      Rule 3: Otherwise, play as close to the center as possible.
    """
    valid_moves = get_valid_moves(board)
    opponent = other_piece(piece)

    # Rule 1: take a winning move if there is one
    for col in valid_moves:
        if is_winning_move(board, col, piece):
            return col

    # Rule 2: block the opponent's winning move
    for col in valid_moves:
        if is_winning_move(board, col, opponent):
            return col

    # Rule 3: prefer the center.
    # The center column is 3. We measure how far each move is from it.
    center = COLS // 2
    closest_distance = min(abs(col - center) for col in valid_moves)

    # There can be a tie (for example columns 2 and 4 are both 1 away).
    # Pick randomly between them, so games are not all the same.
    best_moves = [col for col in valid_moves if abs(col - center) == closest_distance]
    return random.choice(best_moves)


# ===============================================================
# 3. MINIMAX AGENT
# ===============================================================

def score_window(window, piece):
    """
    Give points to a group of 4 spots (a "window").
    Good for me: 3 of my pieces + 1 empty, or 2 of my pieces + 2 empty.
    Bad for me:  3 opponent pieces + 1 empty (they are about to win).
    """
    opponent = other_piece(piece)
    my_count = window.count(piece)
    opp_count = window.count(opponent)
    empty_count = window.count(EMPTY)

    score = 0
    if my_count == 4:
        score += 100                   # 4 in a row (a win)
    elif my_count == 3 and empty_count == 1:
        score += 5                     # 3-in-a-row threat
    elif my_count == 2 and empty_count == 2:
        score += 2                     # 2-in-a-row

    if opp_count == 3 and empty_count == 1:
        score -= 4                     # the opponent has a 3-in-a-row threat

    return score


def score_board(board, piece):
    """
    The evaluation function. It guesses how good the board is for 'piece'
    when minimax can't search all the way to the end of the game.
    It scores center control and 2- and 3-in-a-row threats.
    """
    # Turn the NumPy board into a normal list of lists.
    # This makes grabbing small groups of 4 spots simple and fast.
    grid = board.tolist()
    score = 0

    # Center control: pieces in the middle column are part of more
    # possible 4-in-a-rows, so each one is worth 3 points.
    center_col = [grid[row][COLS // 2] for row in range(ROWS)]
    score += center_col.count(piece) * 3

    # Horizontal windows
    for row in range(ROWS):
        for col in range(COLS - 3):
            window = [grid[row][col + i] for i in range(4)]
            score += score_window(window, piece)

    # Vertical windows
    for row in range(ROWS - 3):
        for col in range(COLS):
            window = [grid[row + i][col] for i in range(4)]
            score += score_window(window, piece)

    # Diagonal windows going up to the right ( / )
    for row in range(ROWS - 3):
        for col in range(COLS - 3):
            window = [grid[row + i][col + i] for i in range(4)]
            score += score_window(window, piece)

    # Diagonal windows going down to the right ( \ )
    for row in range(3, ROWS):
        for col in range(COLS - 3):
            window = [grid[row - i][col + i] for i in range(4)]
            score += score_window(window, piece)

    return score


def order_moves(moves):
    """
    Sort moves so the center columns come first.
    Center moves are usually the best, and checking good moves first
    lets alpha-beta prune MORE branches. It does not change the result.
    """
    center = COLS // 2
    return sorted(moves, key=lambda col: abs(col - center))


def minimax(board, depth, alpha, beta, maximizing, piece, use_pruning):
    """
    Look ahead 'depth' moves and return a score for this board.

    maximizing = True  -> it's MY turn, so I pick the HIGHEST score
    maximizing = False -> it's the OPPONENT's turn, they pick the LOWEST score

    alpha = the best score I am already guaranteed (starts at -infinity)
    beta  = the best score the opponent is already guaranteed (starts at +infinity)
    If use_pruning is True, we stop searching a branch as soon as
    alpha >= beta, because the other player would never let us get there.
    """
    global node_count
    node_count += 1    # we are looking at one more board position

    opponent = other_piece(piece)

    # --- Stop searching if the game is over or we hit the depth limit ---
    if check_win(board, piece):
        return 1000000          # I won: the best possible score
    if check_win(board, opponent):
        return -1000000         # the opponent won: the worst possible score
    if is_draw(board):
        return 0                # draw: nobody wins
    if depth == 0:
        return score_board(board, piece)   # can't look further, so make a guess

    if maximizing:
        # MY turn: try every move and keep the highest score
        best_score = -math.inf
        for col in order_moves(get_valid_moves(board)):
            child = board.copy()                 # copy so we don't change the real board
            drop_piece(child, col, piece)
            score = minimax(child, depth - 1, alpha, beta, False, piece, use_pruning)
            best_score = max(best_score, score)

            if use_pruning:
                alpha = max(alpha, best_score)
                if alpha >= beta:
                    break   # PRUNE: the opponent already has a better option elsewhere
        return best_score

    else:
        # OPPONENT's turn: they try every move and keep the lowest score
        best_score = math.inf
        for col in order_moves(get_valid_moves(board)):
            child = board.copy()
            drop_piece(child, col, opponent)
            score = minimax(child, depth - 1, alpha, beta, True, piece, use_pruning)
            best_score = min(best_score, score)

            if use_pruning:
                beta = min(beta, best_score)
                if alpha >= beta:
                    break   # PRUNE: I already have a better option elsewhere
        return best_score


def minimax_agent(board, piece, depth, use_pruning=True):
    """
    Pick a move using minimax.
    We score every possible move, then pick the best one.
    If several moves tie for best, we pick one of them at random.
    """
    global node_count
    node_count = 0                # start counting nodes for this move
    start_time = time.time()      # start the timer for this move

    move_scores = {}
    for col in get_valid_moves(board):
        child = board.copy()
        drop_piece(child, col, piece)
        # After my move it's the opponent's turn, so maximizing = False.
        # Each top-level move gets its own full (-inf, +inf) window so its
        # score is exact. That way ties are real ties, and the move we pick
        # is the same with or without pruning.
        move_scores[col] = minimax(child, depth - 1, -math.inf, math.inf,
                                   False, piece, use_pruning)

    # Find the best score, then every move that has it (random tie-break)
    best_score = max(move_scores.values())
    best_moves = [col for col in move_scores if move_scores[col] == best_score]
    chosen_move = random.choice(best_moves)

    # Save how much work this move took
    seconds = time.time() - start_time
    minimax_move_log.append((node_count, seconds))

    return chosen_move
