import random
from hw2.player import Player

class RandomPlayer(Player):
    def __init__(self, char, seed=None):
        self.char = char
        if seed is not None:
            random.seed(seed)

    def choose_move(self, state):
        moves = state.get_moves()
        return random.choice(moves)