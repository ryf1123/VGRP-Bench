"""Tests for check_answer. Run from the repository root: python -m pytest test/test_check_answer.py"""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import evaluate
from puzzles.common_get_game_factory import get_game_factory

LATIN = [[1, 2, 3, 4], [2, 1, 4, 3], [3, 4, 1, 2], [4, 3, 2, 1]]
SUDOKU = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
SUMS = {"row": [10] * 4, "col": [10] * 4}


def score(game, answer, start=None, **state):
    """Score an answer whose cells are strings, as they are after parsing."""
    evaluate.GRID_SIZE = len(answer)
    factory = get_game_factory(game)(size=4)
    for name, value in state.items():
        setattr(factory, name, value)
    start = start or [[0] * len(answer) for _ in answer]
    return evaluate.check_answer([[str(cell) for cell in row] for row in answer], copy.deepcopy(start), factory)


@pytest.mark.parametrize("game, state", [
    ("sudoku", {}),
    ("oddevensudoku", {"cell_types": [["b" if cell % 2 else "w" for cell in row] for row in SUDOKU]}),
    ("killersudoku", {"cages": [{"cells": [[0, 0], [0, 1]], "sum": 3}]}),
    ("kakuro", {"current_sums": SUMS}),
])
def test_unfinished_board_is_wrong(game, state):
    assert score(game, SUDOKU, **state)
    one_empty = copy.deepcopy(SUDOKU)
    one_empty[0][0] = 0
    assert not score(game, one_empty, **state)
    assert not score(game, [[0] * 4 for _ in range(4)], **state)


def test_futoshiki_compares_numbers():
    row = list(range(1, 13))
    answer = [row[i:] + row[:i] for i in range(12)]
    signs = {"row": [["<" if a < b else ">" for a, b in zip(r, r[1:])] for r in answer], "col": [[""] * 12] * 11}
    assert score("futoshiki", answer, current_inequalities=signs)
    signs["row"][0][8] = ">"  # 9 > 10
    assert not score("futoshiki", answer, current_inequalities=signs)


def test_jigsawsudoku_checks_regions():
    blocks = [[r // 2 * 2 + c // 2 for c in range(4)] for r in range(4)]
    assert score("jigsawsudoku", SUDOKU, regions=blocks)
    assert not score("jigsawsudoku", LATIN, regions=blocks)


def test_renzoku_missing_dot_means_not_consecutive():
    def dots(pairs):
        return [["1" if abs(a - b) == 1 else "0" for a, b in line] for line in pairs]

    hints = {"row": dots([zip(r, r[1:]) for r in LATIN]), "col": dots([zip(a, b) for a, b in zip(LATIN, LATIN[1:])])}
    assert score("renzoku", LATIN, hints=hints)
    hints["row"][0][0] = "0"
    assert not score("renzoku", LATIN, hints=hints)


def test_thermometer_with_a_gap_is_wrong():
    clues = {"thermometers": [[[0, 0], [0, 1], [0, 2], [0, 3]]], "row_counts": [2, 0, 0, 0], "col_counts": [1, 1, 0, 0]}
    empty = [[0] * 4 for _ in range(3)]
    assert score("thermometers", [["s", "s", 0, 0], *empty], clues=clues)
    clues["col_counts"] = [1, 0, 1, 0]
    assert not score("thermometers", [["s", 0, "s", 0], *empty], clues=clues)


def test_tent_may_touch_the_tree_of_another_pair():
    # The tent in the middle of row 0 touches both trees, but belongs to the left one.
    start = [["tr", 0, "tr", 0], [0] * 4, [0] * 4, [0] * 4]
    clues = {"row_clues": [2, 0, 0, 0], "col_clues": [0, 1, 0, 1]}
    answer = [["tr", "tt", "tr", "tt"], [0] * 4, [0] * 4, [0] * 4]
    assert score("treesandtents", answer, start, clues=clues)
    # Two tents next to one tree, none next to the other.
    start = [[0, "tr", 0, 0], [0] * 4, [0] * 4, [0, 0, 0, "tr"]]
    clues = {"row_clues": [2, 0, 0, 0], "col_clues": [1, 0, 1, 0]}
    answer = [["tt", "tr", "tt", 0], [0] * 4, [0] * 4, [0, 0, 0, "tr"]]
    assert not score("treesandtents", answer, start, clues=clues)


def test_fieldexplore_checks_the_numbers():
    start = [[-1, -1, -1], [-1, 2, -1], [-1, -1, -1]]
    assert score("fieldexplore", [["s", "s", 0], [0, 2, 0], [0, 0, 0]], start)
    assert not score("fieldexplore", [[0, 0, 0], [0, 2, 0], [0, 0, 0]], start)
    assert not score("fieldexplore", [["s", "s", "s"], [0, 2, 0], [0, 0, 0]], start)
