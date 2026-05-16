import numpy as np
import pandas as pd
from hmmlearn import hmm
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_excel('../data/processed/Data_for_diploma_result.xlsx',
                   sheet_name='Относ', index_col=0)
g_series = df['g'].dropna()[1:]
print(g_series)

bins   = [0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.5, 2.0]
labels = ['[0;0.5)', '[0.5;0.8)', '[0.8;0.9)', '[0.9;1.0)',
          '[1.0;1.1)', '[1.1;1.5)', '[1.5;2.0]']

g_disc = pd.cut(g_series, bins=bins, labels=False, include_lowest=True).astype(int)
X = g_disc.values.reshape(-1, 1)

print(f"Наблюдений: {len(X)} кварталов")
print("Распределение по бинам:")
print(pd.Series(g_disc.values, name='count')
        .value_counts().sort_index()
        .rename(index=dict(enumerate(labels))))

N_STATES   = 5
N_OBS      = 7
N_RESTARTS = 250
N_ITER     = 500

state_labels = ['Падение', 'Депрессия', 'Стабилизация', 'Слабый рост', 'Рост']

best_model = None
best_score = -np.inf

print(f"\nЗапускаем Баум-Велч {N_RESTARTS} раз...\n")

for i in range(N_RESTARTS):
    model = hmm.CategoricalHMM(
        n_components=N_STATES,
        n_iter=N_ITER,
        tol=1e-6,
        random_state=i,
        init_params='',
        params='ste'
    )
    np.random.seed(i * 7)
    model.startprob_ = np.array([0.8, 0.2, 0, 0, 0])
    model.transmat_ = np.array([
        np.random.dirichlet([6, 3, 1, 0.2, 0.2]),
        np.random.dirichlet([2, 6, 3, 0.5, 0.5]),
        np.random.dirichlet([0.5, 2, 6, 3, 0.5]),
        np.random.dirichlet([0.2, 0.5, 2, 6, 3]),
        np.random.dirichlet([0.2, 0.2, 0.5, 3, 6]),
    ])

    model.emissionprob_ = np.array([
        np.random.dirichlet([6, 2, 1, 0.5, 0.2, 0.1, 0.1]),
        np.random.dirichlet([2, 5, 3, 1,   0.5, 0.2, 0.1]),
        np.random.dirichlet([0.5, 2, 4, 5, 2,   1,   0.5]),
        np.random.dirichlet([0.1, 0.2, 1, 2, 5,   4,   1]),
        np.random.dirichlet([0.1, 0.1, 0.2, 1, 2,   5,   6]),
    ])
    try:
        model.fit(X)
        score = model.score(X)
        if score > best_score:
            best_score = score
            best_model = model
            print(f"  Restart #{i:2d} -> новый лучший score: {score:.4f}")
        else:
            print(f"  Restart #{i:2d} -> score: {score:.4f}")
    except Exception as e:
        print(f"  Restart #{i:2d} -> ошибка: {e}")

print(f"\n✓ Лучший log-likelihood: {best_score:.4f}")

# Сортировка состояний: Падение -> Рост по моде матрицы эмиссий
mode_bin = np.argmax(best_model.emissionprob_, axis=1)
order    = np.argsort(mode_bin)
rank     = np.argsort(order)

pi_out = best_model.startprob_[order]
A_out  = best_model.transmat_[np.ix_(order, order)]
B_out  = best_model.emissionprob_[order]

print("\n" + "="*60)
print("РЕЗУЛЬТАТЫ АЛГОРИТМА БАУМА-УЭЛША")
print("="*60)

print("\n── Начальные вероятности π ──")
pi_df = pd.DataFrame({'Состояние': state_labels, 'π': pi_out})
print(pi_df.to_string(index=False))

print("\n── Матрица переходов A ──")
A_df = pd.DataFrame(A_out, index=state_labels, columns=state_labels)
print(A_df.round(4).to_string())
print("Проверка (суммы строк):", A_out.sum(axis=1).round(4))

print("\n── Матрица эмиссий B ──")
B_df = pd.DataFrame(B_out, index=state_labels, columns=labels)
print(B_df.round(4).to_string())
print("Проверка (суммы строк):", B_out.sum(axis=1).round(4))

# Исторические состояния (Витерби по обученной модели)
hidden_raw    = best_model.predict(X)
hidden_sorted = rank[hidden_raw]

print("\n── Все исторические кварталы ──")
for i in range(len(X)):
    print(f"  {g_disc.index[i]}: "
          f"g_bin={g_disc.values[i]} ({labels[g_disc.values[i]]}) "
          f"-> {state_labels[hidden_sorted[i]]}")

# Визуализация обученных матриц
state_colors = ['crimson', 'darkorange', 'olive', 'green', 'darkblue']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Результаты алгоритма Баума-Уэлша', fontsize=13, fontweight='bold')

ax = axes[0]
ax.bar(state_labels, pi_out, color=state_colors, alpha=0.85, width=0.6)
for i, v in enumerate(pi_out):
    ax.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)
ax.set_title('Начальные вероятности π')
ax.set_ylabel('Вероятность')
ax.set_ylim(0, max(pi_out) * 1.2)
ax.tick_params(axis='x', rotation=30)

ax = axes[1]
im = ax.imshow(A_out, cmap='YlOrRd', vmin=0, vmax=1)
ax.set_xticks(range(N_STATES)); ax.set_xticklabels(state_labels, rotation=30, fontsize=8)
ax.set_yticks(range(N_STATES)); ax.set_yticklabels(state_labels, fontsize=8)
ax.set_title('Матрица переходов A')
for i in range(N_STATES):
    for j in range(N_STATES):
        ax.text(j, i, f'{A_out[i,j]:.2f}',
                ha='center', va='center', fontsize=8,
                color='black' if A_out[i,j] < 0.6 else 'white')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = axes[2]
im2 = ax.imshow(B_out, cmap='YlGn', vmin=0, vmax=1)
ax.set_xticks(range(N_OBS)); ax.set_xticklabels(labels, rotation=40, fontsize=7)
ax.set_yticks(range(N_STATES)); ax.set_yticklabels(state_labels, fontsize=8)
ax.set_title('Матрица эмиссий B')
for i in range(N_STATES):
    for j in range(N_OBS):
        ax.text(j, i, f'{B_out[i,j]:.2f}',
                ha='center', va='center', fontsize=7,
                color='black' if B_out[i,j] < 0.6 else 'white')
plt.colorbar(im2, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig('../outputs/figures/baum_welch_matrices.png', dpi=150, bbox_inches='tight')
plt.show()

# Сохранение в Excel
with pd.ExcelWriter('../outputs/tables/baum_welch_results.xlsx', engine='openpyxl') as writer:
    pi_df.to_excel(writer, sheet_name='Начальные вероятности π', index=False)
    A_df.round(4).to_excel(writer, sheet_name='Матрица переходов A')
    B_df.round(4).to_excel(writer, sheet_name='Матрица наблюдений B')
    pd.DataFrame({
        'Квартал':         [str(q) for q in g_disc.index],
        'Бин g':           g_disc.values,
        'Бин g (метка)':   [labels[b] for b in g_disc.values],
        'Состояние':       [state_labels[s] for s in hidden_sorted],
    }).to_excel(writer, sheet_name='История состояний', index=False)

