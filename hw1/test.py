import numpy as np
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import functions
from solver_ga import Solver_ga

#Punkt odniesienia (brak uruchomienia silników)
o_t = np.zeros((1, 400))
result = functions.calc_target(o_t)
print("Brak uruchomienia silników ",result)

# Losowe rozwiązanie
o_l = np.random.randint(0, 2, size=(1, 400))
result = functions.calc_target(o_l)
print("Losowe rozwiązanie ",result)

# Uruchomienie 10 modeli z losowymi   ziarnami
results = []
for i in range(10):
    seed = random.randint(0,100)
    solver = Solver_ga(
        q=functions.calc_target,
        g_l=400,
        mu=200,
        p_m=0.01,
        p_c=0.8,
        t_max=100,
        seed=seed
    )
    _, theta_star = solver.solve()
    results.append((seed, theta_star))

print(f"Wyniki funkcji celu dla 10 losowych ziaren")

for seed, theta_star in results:
    print(f"Seed={seed}, Wynik funkcji celu={theta_star:.4f}")

# Jak algorytm zachowuje sie przy zmianie hiperparametru t_max?

t_values = [50 ,60, 80, 95, 110, 140, 170]
mean_results = []

for t in t_values:
    results_for_mu = []
    for i in range(10):
        seed = i
        solver = Solver_ga(
            q=functions.calc_target,
            g_l=400,
            mu=100,
            p_m=0.01,
            p_c=0.8,
            t_max=t,
            seed=seed
        )
        _, theta_star = solver.solve()
        results_for_mu.append(theta_star)

    mean_theta = np.mean(results_for_mu)
    mean_results.append(mean_theta)
    print(f"t_max={t}, średni wynik funkcji celu = {mean_theta:.4f}")

plt.figure(figsize=(8, 7))
plt.plot(t_values, mean_results, marker='o')
plt.axhline(y=-4, color='red', linestyle='--', label="Wartość docelowa -4")
plt.title("Wpływ liczby iteracji na wynik funkcji celu")
plt.xlabel("Liczba iteracji")
plt.ylabel("Średni wynik funkcji celu")
plt.grid(True)
plt.savefig("wynik_t.png")