from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
import pandas as pd
from ID3Solver import ID3Solver

# --- data preprocessing ---
df = pd.read_csv("cardio_prepared.csv")

cols = [c for c in df.columns if c != 'cardio'] + ['cardio']
df = df[cols]

# trening (60%), test (20%), walidacja (20%)
train_df, temp_df = train_test_split(df, test_size=0.4, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

U_train = train_df.values
U_test = val_df.values
U_val = test_df.values

X_train = U_train[:, :-1]
y_train = U_train[:, -1].astype(int)

X_test = U_val[:, :-1]
y_test = U_val[:, -1].astype(int)

X_val = U_test[:, :-1]
y_val = U_test[:, -1].astype(int)

# --- zbior treningowy ---
print("--- Generowanie wykresu dla zbioru TRENINGOWEGO ---")
accuracy = []
f1scores = []
recalls = []
depths = range(1, U_train.shape[1])

for max_depth in depths:

    solver = ID3Solver(max_depth=max_depth)
    solver.fit(X_train, y_train)
    y_pred_train = solver.predict(X_train)

    accuracy.append(accuracy_score(y_train, y_pred_train))
    f1scores.append(f1_score(y_train, y_pred_train, pos_label=1))
    recalls.append(recall_score(y_train, y_pred_train, pos_label=1))

plt.figure(figsize=(10, 6))
plt.plot(depths, accuracy, 'o-', label='Accuracy', color='blue')
plt.plot(depths, recalls, 'o-', label='Recall', color='green')
plt.plot(depths, f1scores, 'o-', label='F1-Score', color='red')

plt.title('Zbiór TRENINGOWY: Jakość klasyfikacji vs Głębokość', fontsize=14)
plt.xlabel('Maksymalna głębokość drzewa (max_depth)', fontsize=12)
plt.ylabel('Wartość metryki', fontsize=12)
plt.xticks(depths)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('wykres_trening.png')

# --- zbior walidacyjny ---
print("\n--- Generowanie wykresu dla zbioru walidacyjnego ---")
accuracy = []
f1scores = []
recalls = []

for max_depth in depths:

    solver = ID3Solver(max_depth=max_depth)
    solver.fit(X_train, y_train)
    y_pred_test = solver.predict(X_test)

    accuracy.append(accuracy_score(y_test, y_pred_test))
    f1scores.append(f1_score(y_test, y_pred_test, pos_label=1))
    recalls.append(recall_score(y_test, y_pred_test, pos_label=1))

plt.figure(figsize=(10, 6))
plt.plot(depths, accuracy, 'o-', label='Accuracy', color='blue')
plt.plot(depths, recalls, 'o-', label='Recall', color='green')
plt.plot(depths, f1scores, 'o-', label='F1-Score', color='red')

plt.title('Zbiór WALIDACYJNY: Jakość klasyfikacji vs Głębokość', fontsize=14)
plt.xlabel('Maksymalna głębokość drzewa (max_depth)', fontsize=12)
plt.ylabel('Wartość metryki', fontsize=12)
plt.xticks(depths)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('wykres_test.png')

# --- analiza ważności atrybutow  ---
print("\n--- Analiza najważniejszych atrybutów ---")

best_depth = 2
best_solver = ID3Solver(max_depth=best_depth)
best_solver.fit(X_train, y_train)

root_id = best_solver.tree.partition_attribute

print(f"Dla głębokości {best_depth}, najważniejszym atrybutem (korzeniem) jest:")
print(f"-> Indeks kolumny: {root_id}")
print(f"-> Nazwa atrybutu: {df.columns[root_id]}")

print("\nAtrybuty na poziomie 2 (dzieci korzenia):")
unique_children_attrs = set()
for value, child in best_solver.tree.children.items():
    if not child.is_leaf:
        unique_children_attrs.add(child.partition_attribute)

print(f"-> indeksy atrybutów użytych w drugim kroku: {unique_children_attrs}")

# --- zbior testowy ---
print(f"\n--- zbior zalidacyjny (max_depth={best_depth}) ---")

val_solver = ID3Solver(max_depth=best_depth)
val_solver.fit(X_train, y_train)
y_pred_val = val_solver.predict(X_val)

print(f"Accuracy:  {accuracy_score(y_val, y_pred_val):.4f}")
print(f"Recall:    {recall_score(y_val, y_pred_val, pos_label=1):.4f}")
print(f"F1-Score:  {f1_score(y_val, y_pred_val, pos_label=1):.4f}")

cm = confusion_matrix(y_val, y_pred_val)
print("\nMacierz Pomyłek (Validation):")
print(pd.DataFrame(cm, index=["Rzeczywiste 0", "Rzeczywiste 1"], columns=["Przewidziane 0", "Przewidziane 1"]))


