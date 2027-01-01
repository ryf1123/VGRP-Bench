from typing import List, Dict, Any, Tuple
import random
import copy
from tqdm import tqdm
import os
import json
import argparse
from multiprocessing import Pool

from puzzles.common_puzzle_factory import PuzzleFactory
from puzzles.common_constriants import Constraint

class ConstraintRowTents(Constraint):
    def check(self, game_state: Dict[str, Any]) -> bool:

        board = game_state["board"]
        # if board[0][0] == 'e' and board[0][1] == 'e':
        #     import ipdb; ipdb.set_trace()
        clues = game_state.get("clues", None)
        if not clues:
            return True
            
        for i, row in enumerate(board):
            if 0 not in row:  # If row is complete
                tent_count = row.count("tt")
                if tent_count != clues["row_clues"][i]:
                    return False
            else:  # If row is incomplete
                tent_count = row.count("tt")
                if tent_count > clues["row_clues"][i]:
                    return False
        return True

class ConstraintColTents(Constraint):
    def check(self, game_state: Dict[str, Any]) -> bool:

        board = game_state["board"]
        clues = game_state.get("clues", None)
        if not clues:
            return True
            
        size = len(board)
        for j in range(size):
            col = [board[i][j] for i in range(size)]
            if 0 not in col:  # If column is complete
                tent_count = col.count("tt")
                if tent_count != clues["col_clues"][j]:
                    return False
            else:  # If column is incomplete
                tent_count = col.count("tt")
                if tent_count > clues["col_clues"][j]:
                    return False
        return True

class ConstraintTentTree(Constraint):
    """
    Check that trees and tents can be paired one to one, each tree with a tent
    that is horizontally or vertically adjacent to it. A tent may also touch the
    tree of another pair.

    While the board is incomplete, an empty cell counts as a possible tent.
    """
    def check(self, game_state: Dict[str, Any]) -> bool:
        board = game_state["board"]
        size = len(board)

        def neighbours(i, j, values):
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < size and 0 <= nj < size and board[ni][nj] in values:
                    yield ni, nj

        def can_pair_all(cells, values):
            """Find a different neighbour for every cell (bipartite matching)."""
            partner = {}

            def assign(cell, seen):
                for other in neighbours(*cell, values):
                    if other not in seen:
                        seen.add(other)
                        if other not in partner or assign(partner[other], seen):
                            partner[other] = cell
                            return True
                return False

            return all(assign(cell, set()) for cell in cells)

        trees = [(i, j) for i in range(size) for j in range(size) if board[i][j] == "tr"]
        tents = [(i, j) for i in range(size) for j in range(size) if board[i][j] == "tt"]
        return can_pair_all(tents, ["tr"]) and can_pair_all(trees, ["tt", 0])

class ConstraintAdjacentTents(Constraint):
    """
    Check if tents are not adjacent (including diagonally).
    """
    def check(self, game_state: Dict[str, Any]) -> bool:
        board = game_state["board"]
        size = len(board)
        
        # Check tents are not adjacent (including diagonally)
        for i in range(size):
            for j in range(size):
                if board[i][j] == "tt":
                    for di in [-1, 0, 1]:
                        for dj in [-1, 0, 1]:
                            if di == 0 and dj == 0:
                                continue
                            ni, nj = i + di, j + dj
                            if 0 <= ni < size and 0 <= nj < size:
                                if board[ni][nj] == "tt":
                                    return False
        return True

class ConstraintTentTreeCount(Constraint):
    """
    Check if:
    1. Number of tents + unallocated cells >= number of trees (during solving)
    2. Number of tents == number of trees (for completed board)
    """
    def check(self, game_state: Dict[str, Any]) -> bool:
        board = game_state["board"]
        size = len(board)
        
        num_trees = sum(row.count("tr") for row in board)
        num_tents = sum(row.count("tt") for row in board)
        num_unallocated = sum(row.count(0) for row in board)
        
        # If board is complete (no unallocated cells)
        if num_unallocated == 0:
            return num_tents == num_trees
        
        # During solving, ensure we can still potentially place enough tents
        return (num_tents + num_unallocated) >= num_trees


class TreesAndTentsPuzzleFactory(PuzzleFactory):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.game_name = "treesandtents"
        self.size = size
        assert size >= 3, "Size must be at least 3"
        
        self.constraints = [
            ConstraintRowTents(),
            ConstraintColTents(),
            ConstraintTentTree(),
            ConstraintAdjacentTents(),
            ConstraintTentTreeCount()
        ]
        
        self.all_possible_values = ["tt", 'e']
        self.num_generator_processes = max(os.cpu_count() // 2, 1)  # Limit to 4 processes or CPU count

    def get_possible_values(self, game_state: Dict[str, Any], row: int, col: int) -> List[str]:
        """Get possible values for a given cell."""
        board = game_state["board"]
        if board[row][col] != 0:  # If cell is already filled
            return []
        
        possible = []
        original_value = board[row][col]
        for value in self.all_possible_values:
            board[row][col] = value
            if self.check(game_state):
                possible.append(value)
        board[row][col] = original_value
        return possible
