from node import Node
import numpy as np


def I(U):
    U = np.array(U)
    unique, counts = np.unique(U[:, -1], return_counts=True)
    prob = counts / np.sum(counts)
    return -np.sum(prob * np.log(prob))


def Inf(d, U):
    U = np.array(U)
    unique_vals, counts = np.unique(U[:, d], return_counts=True)
    total_len = len(U)
    inf = 0

    for i, val in enumerate(unique_vals):
        U_sub = U[U[:, d] == val]
        weight = counts[i] / total_len
        inf += weight * I(U_sub)

    return inf


def InfGain(d, U):
    return I(U) - Inf(d, U)


def most_frequent_class(U):
    if len(U) == 0: return None
    vals, counts = np.unique(U[:, -1], return_counts=True)
    return vals[np.argmax(counts)]


def ID3(D, U, max_depth=None, current_depth=0):

    U = np.array(U)
    cur = most_frequent_class(U)

    # sprawdzmay czy wszystkie liscie są jednakowe, zwracamy go
    unique_classes = np.unique(U[:, -1])
    if len(unique_classes) == 1:
        return Node(is_leaf=True, target=unique_classes[0],most_frequent=cur)

    # jeśli osiągnieto max głębokość lub skończył się zbiór, zwracamy liścia,
    # który najczęściej się pojawia
    if len(D) == 0 or (max_depth is not None and current_depth == max_depth):
        return Node(is_leaf=True, target=most_frequent_class(U),most_frequent=cur)

    # szukamy d, które maksymalizuje InfGain
    best_gain = -1
    best_attr = None

    for d in D:
        gain = InfGain(d, U)
        if gain > best_gain:
            best_gain = gain
            best_attr = d

    if best_attr is None:
        return Node(is_leaf=True, target=most_frequent_class(U),most_frequent=cur)

    # towrzymy wezel wg najlepszego atrybutu
    node = Node(is_leaf=False, partition_attribute=best_attr,most_frequent=cur)

    # zbiór bez tego atrybutu
    new_D = [attr for attr in D if attr != best_attr]

    # unikalne wartości najlepszego atrybutu
    unique_vals_in_attr = np.unique(U[:, best_attr])

    for val in unique_vals_in_attr:
        # tworzenie podzbioru Uj
        U_j = U[U[:, best_attr] == val]

        if len(U_j) == 0:
            child = Node(is_leaf=True, target=most_frequent_class(U))
        else:
            # rekurencja na nowym zbiorze D i nowym podzbiorze U_j
            child = ID3(new_D, U_j, max_depth, current_depth + 1)

        node.children[val] = child

    return node

def predict_row(node, row):
    if node.is_leaf:
        return node.target

    partition_attribute = row[node.partition_attribute]

    # jesli node ma dzieci, idziemy wgłąb
    if partition_attribute in node.children:
        return predict_row(node.children[partition_attribute], row)
    else:
        # nie mamy ścieżki dla danej wartości, więc zostawiamy wartość klasy
        # z której przyszliśmy
        return node.most_frequent
