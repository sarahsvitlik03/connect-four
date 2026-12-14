# game.py
# This file holds the Connect Four board and the rules of the game.
# It does NOT contain any AI. The agents live in agents.py.

import numpy as np

# Board size for standard Connect Four: 6 rows and 7 columns
ROWS = 6
COLS = 7

# The numbers we store in the board
EMPTY = 0     # an empty spot
PLAYER1 = 1   # pieces for the player who goes first
PLAYER2 = 2   # pieces for the player who goes second


def create_board():
    """Make a new empty board (a 6x7 grid filled with zeros)."""
    # np.zeros makes a grid full of 0s, and 0 means EMPTY
    return np.zeros((ROWS, COLS), dtype=int)


def is_valid_move(board, col):
    """A column is a valid move if its top spot is still empty."""
    # Row 0 is the BOTTOM of the board and row 5 is the TOP.
    # If the top spot is empty, there is still room in this column.
    return board[ROWS - 1][col] == EMPTY


def get_valid_moves(board):
    """Return a list of all the columns that are not full."""
    valid_moves = []
    for col in range(COLS):
        if is_valid_move(board, col):
            valid_moves.append(col)
    return valid_moves


def get_next_open_row(board, col):
    """Find the lowest empty row in a column (where a piece would land)."""
    # Start at the bottom (row 0) and go up until we find an empty spot
    for row in range(ROWS):
        if board[row][col] == EMPTY:
            return row
    return None  # the column is full (we should never get here if we check first)


def drop_piece(board, col, piece):
    """Drop a piece into a column. It falls to the lowest empty spot."""
    row = get_next_open_row(board, col)
    board[row][col] = piece


def check_win(board, piece):
    """Return True if this piece has 4 in a row anywhere on the board."""
    # Turn the NumPy board into a normal list of lists first.
    # Reading single spots from a list is much faster than from NumPy,
    # and minimax calls this function many thousands of times.
    board = board.tolist()

    # 1) Check horizontal (left to right) lines
    for row in range(ROWS):
        for col in range(COLS - 3):  # stop 3 early so we don't go off the edge
            if (board[row][col] == piece and board[row][col + 1] == piece and
                    board[row][col + 2] == piece and board[row][col + 3] == piece):
                return True

    # 2) Check vertical (up and down) lines
    for row in range(ROWS - 3):
        for col in range(COLS):
            if (board[row][col] == piece and board[row + 1][col] == piece and
                    board[row + 2][col] == piece and board[row + 3][col] == piece):
                return True

    # 3) Check diagonals that go up to the right ( / )
    for row in range(ROWS - 3):
        for col in range(COLS - 3):
            if (board[row][col] == piece and board[row + 1][col + 1] == piece and
                    board[row + 2][col + 2] == piece and board[row + 3][col + 3] == piece):
                return True

    # 4) Check diagonals that go down to the right ( \ )
    for row in range(3, ROWS):
        for col in range(COLS - 3):
            if (board[row][col] == piece and board[row - 1][col + 1] == piece and
                    board[row - 2][col + 2] == piece and board[row - 3][col + 3] == piece):
                return True

    # No 4 in a row found
    return False


def is_draw(board):
    """The game is a draw when the board is full (no valid moves left)."""
    return len(get_valid_moves(board)) == 0


def other_piece(piece):
    """Return the opponent's piece. If I am 1 the opponent is 2, and the other way around."""
    if piece == PLAYER1:
        return PLAYER2
    return PLAYER1


def print_board(board):
    """Show the board in the terminal."""
    # We store row 0 at the bottom, but print() shows row 0 at the top,
    # so we flip the board upside down before printing it.
    print(np.flip(board, 0))
    print()
