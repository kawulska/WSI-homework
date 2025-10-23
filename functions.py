import numpy as np


def calc_path(control: np.ndarray, time: int = 200, dt: float = 0.1):
    pathx = []
    pathz = []
    posx = np.zeros(control.shape[:-1])
    posz = np.zeros(control.shape[:-1])
    velx = np.zeros(control.shape[:-1])
    velz = np.zeros(control.shape[:-1])
    control = control.reshape(*control.shape[:-1], time, 2)
    t = 0
    pathx.append(posx)
    pathz.append(posz)
    while (posz >= 0).any():
        if t < time:
            cx = control[..., t, 0]
            cz = control[..., t, 1]
        else:
            cx = 0
            cz = 0
        velx = velx + (cx * 15 - 0.5 * velx) * dt
        velz = velz + (cz * 15 - 9.8 - 0.5 * velz) * dt
        velx = velx * (posz >= 0)
        velz = velz * (posz >= 0)
        posx = posx + velx * dt
        posz = posz + velz * dt
        pathx.append(posx)
        pathz.append(posz)
        t += 1
    return pathx, pathz


def calc_target(control: np.ndarray):
    pathx, pathz = calc_path(control)
    return -(pathx[-1] - 350) ** 2

#Ocena populacji funckji celu q
def evaluate(q, population):
    return np.array([q(ind) for ind in population])

#Znajduje najlepszego osobnika z populacji, zwraca jego indeks i wartość
def find_best(population, fitness_values):
    idx_best = np.argmax(fitness_values)
    return population[idx_best], fitness_values[idx_best]

#Selekcja ruletkowa
def roulette_selection(population, fitness_values, mu):
    f = fitness_values - np.min(fitness_values) + 1e-9
    p = f / np.sum(f)
    idx = np.random.choice(len(population), size=mu, p=p)
    return population[idx]

def mutation(M, p_m):
    mask = np.random.rand(*M.shape) < p_m
    M[mask] = 1 - M[mask]
    return M

#Krzyżowanie osobników, dwóch rodziców zastujemy ich dziećmi
def crossover(R, p_m, p_c):
    μ, L = R.shape
    M = np.empty_like(R)
    perm = np.random.permutation(μ)
    for i in range(0, μ, 2):
        a = R[perm[i]]
        b = R[perm[(i + 1) % μ]]
        if np.random.rand() < p_c:
            point = np.random.randint(1, L)
            c1 = np.concatenate([a[:point], b[point:]])
            c2 = np.concatenate([b[:point], a[point:]])
        else:
            c1, c2 = a.copy(), b.copy()
        M[i] = c1
        if i + 1 < μ:
            M[i + 1] = c2
    M = mutation(M, p_m)
    return M

def genetic_algorithm(q, g_l, μ, p_m, p_c, t_max,seed):
    if seed is not None:
        np.random.seed(seed)
    t = 0
    P0 = np.random.randint(0, 2, size=(μ, g_l))
    o = evaluate(q,P0)
    x_star, theta_star = find_best(P0, o)

    P_t = P0.copy()
    while t < t_max:
        R = roulette_selection(P_t, o, μ)
        M = crossover(R, p_m, p_c)
        o_M = evaluate(q,M)
        x_star_t, theta_star_t = find_best(M, o_M)
        if theta_star_t > theta_star:
            theta_star = theta_star_t
            x_star = x_star_t
        P_t = M
        o = o_M
        t += 1
    return x_star, theta_star

