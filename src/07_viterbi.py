import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from hmmlearn import hmm

state_labels = ['Падение', 'Депрессия', 'Стабилизация', 'Слабый рост', 'Рост']
obs_labels   = ['[0;0.5)', '[0.5;0.8)', '[0.8;0.9)', '[0.9;1.0)',
                '[1.0;1.1)', '[1.1;1.5)', '[1.5;2.0]']
state_colors = ['red', 'orange', 'gold', 'green', 'blue']

N_STATES = 5
N_OBS    = 7

startprob = np.array([0.20, 0.80, 0.00, 0.00, 0.00])

A = np.array([
    [0.40, 0.30, 0.25, 0.01, 0.04],
    [0.20, 0.45, 0.25, 0.05, 0.05],
    [0.10, 0.20, 0.50, 0.15, 0.05],
    [0.05, 0.30, 0.05, 0.40, 0.20],
    [0.10, 0.05, 0.10, 0.05, 0.70],
])

B = np.array([
    [0.60, 0.30, 0.07, 0.02, 0.01, 0.00, 0.00],
    [0.15, 0.45, 0.25, 0.10, 0.04, 0.01, 0.00],
    [0.02, 0.10, 0.28, 0.38, 0.15, 0.06, 0.01],
    [0.00, 0.02, 0.05, 0.18, 0.40, 0.30, 0.05],
    [0.00, 0.00, 0.01, 0.04, 0.15, 0.45, 0.35],
])


viterbi_model = hmm.CategoricalHMM(n_components=N_STATES, n_iter=1,
                                    init_params='', params='')
viterbi_model.startprob_    = startprob
viterbi_model.transmat_     = A
viterbi_model.emissionprob_ = B


df = pd.read_excel('../data/processed/Data_for_diploma_result.xlsx',
                   sheet_name='Относ', index_col=0)
g_series = df['g'].dropna()[1:]

bins   = [0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.5, 2.0]
g_disc = pd.cut(g_series, bins=bins, labels=False, include_lowest=True).astype(int)
X_hist = g_disc.values.reshape(-1, 1)


hist_states = viterbi_model.predict(X_hist)
start_state = hist_states[-1]

# ── Вывод результатов в консоль ──
print("── Декодированная последовательность состояний (Витерби) ──")
for i in range(len(X_hist)):
    print(f"  {g_series.index[i]}: "
          f"g_bin={g_disc.values[i]} ({obs_labels[g_disc.values[i]]}) "
          f"-> {state_labels[hist_states[i]]}")

print(f"\nСтартовое состояние для прогноза: {state_labels[start_state]}")
print(f"\nПоследовательность состояний: {list(hist_states)}")


T = len(hist_states)
x = np.arange(T)
quarters = [str(q) for q in g_series.index]

fig, ax = plt.subplots(figsize=(16, 5))
fig.patch.set_facecolor('whitesmoke')
ax.set_facecolor('whitesmoke')

# Линия траектории
ax.plot(x, hist_states, color='darkslategray', linewidth=2.0, zorder=3, alpha=0.85)


for t in range(T):
    s = hist_states[t]
    ax.scatter(t, s, color=state_colors[s], s=70, zorder=5,
               edgecolors='white', linewidths=0.6)


for s in range(N_STATES):
    ax.axhspan(s - 0.45, s + 0.45, color=state_colors[s], alpha=0.06, zorder=0)

ax.set_yticks(range(N_STATES))
ax.set_yticklabels([f'S{i+1}: {state_labels[i]}' for i in range(N_STATES)], fontsize=9)
ax.set_xticks(x[::2])
ax.set_xticklabels([quarters[i] for i in range(0, T, 2)], rotation=45, fontsize=7.5, ha='right')
ax.set_xlim(-0.7, T - 0.3)
ax.set_ylim(-0.6, N_STATES - 0.4)

ax.set_title(
    'Декодированная последовательность скрытых состояний рынка недвижимости\n'
    '(алгоритм Витерби)',
    fontsize=11, fontweight='bold'
)

patches = [mpatches.Patch(color=state_colors[i],
           label=f'S{i+1}: {state_labels[i]}') for i in range(N_STATES)]
ax.legend(handles=patches, loc='upper left', fontsize=8.5,
          framealpha=0.92, edgecolor='lightgray', ncol=5,
          bbox_to_anchor=(0, 1.0))

ax.grid(axis='y', linestyle='--', alpha=0.3)
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('../outputs/figures/viterbi_history.png', dpi=150,
            bbox_inches='tight', facecolor='darkslategray')
plt.show()
print("Saved: outputs/figures/viterbi_history.png")

# ── Сохраняем результат в CSV ──
result_df = pd.DataFrame({
    'Дата':           [str(q) for q in g_series.index],
    'Бин g':          g_disc.values,
    'Бин g (метка)':  [obs_labels[b] for b in g_disc.values],
    'Состояние':      [state_labels[s] for s in hist_states],
})
result_df.to_csv('../outputs/tables/viterbi_history.csv',
                 index=False, encoding='utf-8-sig')
print("Saved: outputs/tables/viterbi_history.csv")
