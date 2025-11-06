from hw2.player import Player
from hw2.minimax import minimax


class MinimaxPlayer(Player):
    def __init__(self, char, depth=3, seed=0):
        super().__init__(char)
        self.depth = depth
        self.seed = seed
    def choose_move(self, state):
        score, move = minimax(state, self.depth, -float('inf'), float('inf'),
                              maximizing_player=self,seed = self.seed)
        return move