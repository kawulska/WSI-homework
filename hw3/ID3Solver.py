from abc import ABC, abstractmethod
import numpy as np

from hw3.functions import ID3
from hw3.solver import Solver
from hw3.functions import predict_row


class ID3Solver(Solver):

    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None

    def get_parameters(self):
        return {"max_depth": self.max_depth}

    def fit(self, X, y):

        X = np.array(X)
        y = np.array(y)

        if len(y.shape) == 1:
            y = y.reshape(-1, 1)

        # tworzymy U do algorytmu ID3
        U = np.concatenate((X, y), axis=1)

        D = list(range(X.shape[1]))

        self.tree = ID3(D, U, max_depth=self.max_depth)

    def predict(self, X):

        X = np.array(X)
        predictions = []

        for row in X:
            pred = predict_row(self.tree, row)
            predictions.append(pred)

        return predictions