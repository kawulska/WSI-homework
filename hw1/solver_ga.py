import numpy as np
from solver import Solver
from functions import genetic_algorithm

class Solver_ga(Solver):
    def __init__(self, q, g_l, mu, p_m, p_c, t_max, seed=None):
        self.q = q          # funkcja celu
        self.g_l = g_l      # długość     enomu
        self.mu = mu        # rozmiar populacji
        self.p_m = p_m      # prawdopodobieństwo mutacji
        self.p_c = p_c      # prawdopodobieństwo krzyżowania
        self.t_max = t_max  # maksymalna liczba iteracji
        self.seed = seed if seed is not None else np.random.randint(0, 10_000)

    def get_parameters(self):
        return {
            "g_l": self.g_l,
            "mu": self.mu,
            "p_m": self.p_m,
            "p_c": self.p_c,
            "t_max": self.t_max,
            "seed": self.seed
        }

    def solve(self):
        np.random.seed(self.seed)
        result = genetic_algorithm(
            self.q, self.g_l, self.mu, self.p_m, self.p_c, self.t_max, self.seed
        )
        return result