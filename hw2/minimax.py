import math
import random

from hw2.player import Player
from hw2.dots_and_boxes import DotsAndBoxesState

# roznica punktów graczy (liczby pudelek) - heurystyka
def evaluate_state(state: DotsAndBoxesState, player: Player) -> int:
    scores = state.get_scores()
    return scores[player] - scores[[p for p in state.get_players() if p != player][0]]

def minimax(state: DotsAndBoxesState, depth: int, alpha: float, beta: float,
            maximizing_player: Player, seed: int):
    rng = random.Random(seed)

    # warunek stopu
    if depth == 0 or state.is_finished():
        # ocena zawsze z punktu widzenia max !!!
        score = evaluate_state(state, maximizing_player)

        # jeśli teraz jest ruch gracza min to odwracamy znak
        # bo stan dobry dla max jest zły dla niego (ruch mina)
        # dzięki temu wynik zawsze odzwierciedla perspektywę gracza aktualnie na ruchu
        if state.get_current_player() != maximizing_player:
            score = -score
        return score, None

    # jeśli nie ma ruchów, zwracamy wynik końcowy
    moves = list(state.get_moves())
    if not moves:
        return evaluate_state(state, maximizing_player), None

    best_moves = []
    if state.get_current_player() == maximizing_player:
        value = -math.inf
        for move in moves:
            new_state = state.make_move(move)
            eval_score, _ = minimax(new_state, depth - 1, alpha, beta, maximizing_player,seed)

            if eval_score > value:
                value = eval_score
                best_moves = [move]
            # jeśli będzie kilka tak samo dobrych ruchów, dodajemy do listy a potem losujemy jeden
            elif eval_score == value:
                best_moves.append(move)
            # szukamy max
            alpha = max(alpha, value)
            # przycinamy gałąź
            if beta <= alpha:
                break

        return value, rng.choice(best_moves)
    else:
        value = math.inf
        for move in moves:
            new_state = state.make_move(move)
            eval_score, _ = minimax(new_state, depth - 1, alpha, beta, maximizing_player,seed)

            if eval_score < value:
                value = eval_score
                best_moves = [move]
            elif eval_score == value:
                best_moves.append(move)

            # szukamy min
            beta = min(beta, value)
            if beta <= alpha:
                break

        return value, rng.choice(best_moves)

