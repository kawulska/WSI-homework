from hw2.dots_and_boxes import DotsAndBoxes
from hw2.minimaxplayer import MinimaxPlayer
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from hw2.randomplayer import RandomPlayer
matplotlib.use('Agg')

# test pojedynczej gry
p1 = MinimaxPlayer('1', depth=2, seed=0)
p2 = MinimaxPlayer('2', depth=2, seed=5)

game = DotsAndBoxes(size=4, first_player=p1, second_player=p2)

while not game.is_finished():
    move = game.get_current_player().choose_move(game.state)
    game.make_move(move)
    print(game)
    print('-----------------')
winner = game.get_winner()
final_scores = game.state.get_scores()
print(f"Końcowy wynik: Gracz 1 = {final_scores[p1]},\n Gracz 2 = {final_scores[p2]}")
if winner is None:
    print("\nRemis!")
else:
    print(f"\nZwycięzca: Gracz {winner.char} ")

# gramy z przypadkowym graczem
size = 4
n = 50
wins_minimax = 0

for i in range(n):
    p1 = MinimaxPlayer('1', depth=2, seed=i+80)
    p2 = RandomPlayer('2', seed=i)

    game = DotsAndBoxes(size=size, first_player=p1, second_player=p2)

    while not game.is_finished():
        move = game.get_current_player().choose_move(game.state)
        game.make_move(move)

    winner = game.get_winner()
    if winner is not None and winner.char == '1':
        wins_minimax += 1

print(f"Minimax wygrał {wins_minimax}/{n} gier")


# heatmapa dla różnych kombinacji depth dla danego wymiaru planszy size.
# chcemy sprawdzic przy losowych ziarnach, ile razy nasi gracze zwyciężą,
# a ile zremisują

size = 4
n = 20
depths = [1, 2, 3,4]
matrix_p1 = np.zeros((len(depths), len(depths)), dtype=int)
matrix_p2 = np.zeros((len(depths), len(depths)), dtype=int)
matrix_draws = np.zeros((len(depths), len(depths)), dtype=int)

for i, d1 in enumerate(depths):
    for j, d2 in enumerate(depths):
        p1_wins = 0
        draws = 0

        for k in range(n):
            # losowe ziarna dla dwóch graczy
            p1 = MinimaxPlayer('1', depth=d1,seed=k+50544)
            p2 = MinimaxPlayer('2', depth=d2,seed=k+504)
            game = DotsAndBoxes(size=size, first_player=p1, second_player=p2)

            while not game.is_finished():
                move = game.get_current_player().choose_move(game.state)
                game.make_move(move)

            winner = game.get_winner()
            if winner is None:
                draws += 1
            elif winner.char == '1':
                p1_wins += 1



        matrix_p1[i, j] = p1_wins
        matrix_draws[i, j] = draws


total_games = n * 2
matrix_p1_percent = matrix_p1 / total_games * 100
matrix_draws_percent = matrix_draws / total_games * 100


print("Wygrane gracza 1 (%)")
print(matrix_p1_percent)
print("Remisy (%)")
print(matrix_draws_percent)

# # tworzenie heatmap
def save_heatmap(matrix, title, filename, cmap):
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, cmap=cmap, origin='upper')
    plt.title(title, fontsize=12)
    plt.xlabel("Depth player 2")
    plt.ylabel("Depth player 1")
    plt.xticks(range(len(depths)), depths)
    plt.yticks(range(len(depths)), depths)
    for i in range(len(depths)):
        for j in range(len(depths)):
            plt.text(j, i, f"{matrix[i, j]:.0f}%", ha="center", va="center", color="black")
    plt.colorbar(label="Percent of games")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


#save_heatmap(matrix_p1_percent, "Wins player 1", f"size4_p1.png", "Greens")
#save_heatmap(matrix_draws_percent, "Ties ", f"size4_draws.png", "Blues")


# sprawdzamy czy w algorytmie ma znaczenie, który gracz zaczyna pierwszy
# macierze dla sytuacji, gdy gracz 1 zaczyna oraz gdy gracz 2 zaczyna

size = 4
n = 10
depths = [1, 2, 3, 4]

matrix_p1_starts = np.zeros((len(depths), len(depths)), dtype=int)
matrix_p2_starts = np.zeros((len(depths), len(depths)), dtype=int)

for i, d1 in enumerate(depths):
    for j, d2 in enumerate(depths):
        p1_starts_wins = 0
        p2_starts_wins = 0
        draws = 0

        # 1 - gracz 1 zaczyna
        for k in range(n):
            p1 = MinimaxPlayer('1', depth=d1, seed=k + 850)
            p2 = MinimaxPlayer('2', depth=d2, seed=k + 850)
            game = DotsAndBoxes(size=size, first_player=p1, second_player=p2)

            while not game.is_finished():
                move = game.get_current_player().choose_move(game.state)
                game.make_move(move)

            winner = game.get_winner()
            if winner is not None and winner.char == '1':
                p1_starts_wins += 1

        # 2 - gracz 2 zaczyna
        for k in range(n):
            p1 = MinimaxPlayer('1', depth=d1, seed=k + 1040)  # inny seed dla różnorodności
            p2 = MinimaxPlayer('2', depth=d2, seed=k + 1040)
            game = DotsAndBoxes(size=size, first_player=p2, second_player=p1)

            while not game.is_finished():
                move = game.get_current_player().choose_move(game.state)
                game.make_move(move)

            winner = game.get_winner()
            if winner is not None and winner.char == '1':
                p2_starts_wins += 1

        matrix_p1_starts[i, j] = p1_starts_wins
        matrix_p2_starts[i, j] = p2_starts_wins

print("Gdy gracz 1 zaczyna:")
print(matrix_p1_starts)

print("\nGdy gracz 2 zaczyna:")
print(matrix_p2_starts)

advantage = matrix_p1_starts - matrix_p2_starts
print("\nRóżnica:")
print(advantage)

total_games = n * 2
matrix_p1_percent = matrix_p1_starts / total_games * 100
matrix_p2_percent = matrix_p2_starts / total_games * 100

# save_heatmap(matrix_p1_percent, "Wins player 1 when starts player 1", f"size4_1_p1.png", "Greens")
#save_heatmap(matrix_p2_percent, "Wins player 1 when starts player 2", f"size4_2_p2.png", "Blues")