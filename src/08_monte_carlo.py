import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import pandas as pd

state_labels = ['Падение', 'Депрессия', 'Стабилизация', 'Слабый рост', 'Рост']
state_colors = ['red', 'orange', 'gold', 'green', 'blue']
N_STATES = 5
N_QUARTERS = 12

A = np.array([
    [0.40, 0.30, 0.25, 0.01, 0.04],
    [0.20, 0.45, 0.25, 0.05, 0.05],
    [0.10, 0.20, 0.50, 0.15, 0.05],
    [0.05, 0.30, 0.05, 0.40, 0.20],
    [0.10, 0.05, 0.10, 0.05, 0.70],
])

start_state = 2
np.random.seed(42)
N_RUNS = 500000

all_states = np.zeros((N_RUNS, N_QUARTERS), dtype=int)
for run in range(N_RUNS):
    s = start_state
    for t in range(N_QUARTERS):
        s = np.random.choice(N_STATES, p=A[s])
        all_states[run, t] = s

state_probs = np.array([
    [np.mean(all_states[:, t] == s) for s in range(N_STATES)]
    for t in range(N_QUARTERS)
])

quarters_str = [f'Q{i+1}' for i in range(N_QUARTERS)]

good_share = np.mean(all_states >= 3, axis=1)
bad_share  = np.mean(all_states <= 1, axis=1)

final_state = all_states[:, -1]

mask_opt  = (final_state >= 3) & (good_share >= 0.4)
mask_pos  = (final_state >= 3) & ~mask_opt
mask_base = (final_state == 2)
mask_neg  = (final_state <= 1) & (bad_share < 0.5)
mask_pess = (final_state <= 1) & (bad_share >= 0.5)

p_opt  = mask_opt.mean()
p_pos  = mask_pos.mean()
p_base = mask_base.mean()
p_neg  = mask_neg.mean()
p_pess = mask_pess.mean()
p_rest = 1 - p_opt - p_pos - p_base - p_neg - p_pess

print("═" * 55)
print("ВЕРОЯТНОСТИ СЦЕНАРИЕВ")
print("═" * 55)
scenarios = [
    ("Оптимистичный",      mask_opt,  p_opt,  state_colors[4]),
    ("Умеренно позитивный",mask_pos,  p_pos,  state_colors[3]),
    ("Базовый",            mask_base, p_base, state_colors[2]),
    ("Умеренно негативный",mask_neg,  p_neg,  state_colors[1]),
    ("Пессимистичный",     mask_pess, p_pess, state_colors[0]),
]
for name, _, prob, _ in scenarios:
    print(f"  {name:<22} {prob:.1%}")
print(f"  {'Прочие':<22} {p_rest:.1%}")
print(f"  {'Итого':<22} {p_opt+p_pos+p_base+p_neg+p_pess+p_rest:.1%}")


def get_representative(mask, all_states, state_probs):
    """Из симуляций под маской выбирает наиболее типичную траекторию."""
    if mask.sum() == 0:
        return None
    indices = np.where(mask)[0]
    subset  = all_states[indices]
    log_p   = np.log(state_probs + 1e-12)
    scores  = log_p[np.arange(N_QUARTERS), subset].sum(axis=1)
    best    = np.argmax(scores)
    return subset[best]

rep_paths = {name: get_representative(mask, all_states, state_probs)
             for name, mask, _, _ in scenarios}

first_growth = np.full(N_RUNS, np.nan)
for run in range(N_RUNS):
    hits = np.where(all_states[run] == 4)[0]
    if len(hits) > 0:
        first_growth[run] = hits[0] + 1

p_ever_growth = np.mean(~np.isnan(first_growth))
mean_first    = np.nanmean(first_growth)
print(f"\nВероятность хотя бы раз достичь «Роста» за {N_QUARTERS} кв.: {p_ever_growth:.1%}")
print(f"Среднее время первого достижения «Роста»: Q{mean_first:.1f}")

first_growth_dist = np.array([
    np.mean(first_growth == t+1) for t in range(N_QUARTERS)
])

fig = plt.figure(figsize=(18, 16))
fig.patch.set_facecolor('whitesmoke')
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.50, wspace=0.35)

scenario_colors_map = {
    'Оптимистичный':       'darkblue',
    'Умеренно позитивный': 'green',
    'Базовый':             'olive',
    'Умеренно негативный': 'darkorange',
    'Пессимистичный':      'crimson',
}
x = np.arange(N_QUARTERS)

# ── График 1: репрезентативные траектории ──
ax_traj = fig.add_subplot(gs[0, :])
ax_traj.set_facecolor('whitesmoke')

sample_idx = np.random.choice(N_RUNS, size=200, replace=False)
for run in sample_idx:
    ax_traj.plot(x, all_states[run], color='gray', alpha=0.04, linewidth=0.7)

ls_map = ['-', '--', '-.', ':', (0, (3,1,1,1))]
for i, (name, mask, prob, _) in enumerate(scenarios):
    path = rep_paths[name]
    if path is None:
        continue
    color = scenario_colors_map[name]
    ax_traj.plot(x, path, color=color, linewidth=2.5,
                 linestyle=ls_map[i], marker='o', markersize=5,
                 label=f'{name} ({prob:.1%})', zorder=5+i, alpha=0.92)

ax_traj.set_yticks(range(N_STATES))
ax_traj.set_yticklabels([f'S{i+1}: {state_labels[i]}' for i in range(N_STATES)], fontsize=9)
ax_traj.set_xticks(x)
ax_traj.set_xticklabels(quarters_str, rotation=45, fontsize=8)
ax_traj.set_xlim(-0.5, N_QUARTERS - 0.5)
ax_traj.set_title(
    'Репрезентативные траектории пяти сценариев развития рынка\n'
    '(каждая линия — реальная симуляция, наиболее типичная для своего сценария)',
    fontsize=10, fontweight='bold'
)
ax_traj.legend(fontsize=9, loc='upper right', ncol=2, framealpha=0.9, edgecolor='gray')
ax_traj.grid(axis='y', linestyle='--', alpha=0.35)
ax_traj.spines[['top', 'right']].set_visible(False)

# ── График 2: pie chart ──
ax_pie = fig.add_subplot(gs[1, 0])
ax_pie.set_facecolor('#f9f8f5')
probs_pie  = [p for _, _, p, _ in scenarios]
colors_pie = [scenario_colors_map[name] for name, _, _, _ in scenarios]
wedges, texts, autotexts = ax_pie.pie(
    probs_pie, labels=None, colors=colors_pie,
    autopct='%1.1f%%', startangle=90,
    pctdistance=0.75,
    wedgeprops=dict(linewidth=1.5, edgecolor='white')
)
for at in autotexts:
    at.set_fontsize(9)
    at.set_color('white')
    at.set_fontweight('bold')
ax_pie.legend(wedges, [name for name, *_ in scenarios],
              loc='lower center', bbox_to_anchor=(0.5, -0.18),
              fontsize=8, ncol=2, framealpha=0.9, edgecolor='lightgray')
ax_pie.set_title('Распределение вероятностей\nсценариев', fontsize=10, fontweight='bold')

# ── График 3: первое достижение «Роста» ──
ax_hit = fig.add_subplot(gs[1, 1])
ax_hit.set_facecolor('whitesmoke')

cumulative_growth = np.cumsum(first_growth_dist)
ax_hit.bar(x, first_growth_dist * 100, color='darkblue', alpha=0.75,
           width=0.7, label='Впервые достигли в квартале t')
ax_hit_r = ax_hit.twinx()
ax_hit_r.plot(x, cumulative_growth * 100, color='crimson',
              linewidth=2.5, marker='o', markersize=4,
              label=f'Накопленная (итого {p_ever_growth:.1%})')
ax_hit_r.set_ylabel('Накопл. вероятность, %', fontsize=9, color='crimson')
ax_hit_r.tick_params(axis='y', labelcolor='crimson')
ax_hit_r.set_ylim(0, 100)
ax_hit_r.axhline(50, color='crimson', linestyle=':', linewidth=1, alpha=0.5)
ax_hit_r.axvline(mean_first - 1, color='gray', linestyle='--', linewidth=1.2, alpha=0.6)
ax_hit_r.text(mean_first - 0.7, 5, f'Среднее: Q{mean_first:.1f}', fontsize=8, color='gray')

ax_hit.set_xticks(x[::2])
ax_hit.set_xticklabels([quarters_str[i] for i in range(0, N_QUARTERS, 2)], rotation=45, fontsize=8)
ax_hit.set_ylabel('P(первое достижение), %', fontsize=9)
ax_hit.set_title(f'Время первого достижения состояния «Рост»\n(вероятность хотя бы раз = {p_ever_growth:.1%})',
                 fontsize=10, fontweight='bold')
lines1, labels1 = ax_hit.get_legend_handles_labels()
lines2, labels2 = ax_hit_r.get_legend_handles_labels()
ax_hit.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='center right',
              framealpha=0.9, edgecolor='lightgray')
ax_hit.spines[['top']].set_visible(False)
ax_hit.grid(axis='y', linestyle='--', alpha=0.3)

# ── График 4: сводное распределение ──
ax_area = fig.add_subplot(gs[2, :])
ax_area.set_facecolor('whitesmoke')

bottom_area = np.zeros(N_QUARTERS)
for j, (name, mask, prob, _) in enumerate(scenarios):
    heights = np.full(N_QUARTERS, prob)
    ax_area.fill_between(x, bottom_area, bottom_area + heights,
                         color=scenario_colors_map[name], alpha=0.82,
                         label=f'{name} ({prob:.1%})')
    mid_y = bottom_area + heights / 2
    if prob > 0.07:
        ax_area.text(N_QUARTERS // 2, mid_y[0],
                     f'{name}  {prob:.1%}',
                     ha='center', va='center',
                     fontsize=9, fontweight='bold', color='white')
    bottom_area += heights

ax_area.set_xlim(-0.5, N_QUARTERS - 0.5)
ax_area.set_ylim(0, 1)
ax_area.set_xticks(x)
ax_area.set_xticklabels(quarters_str, rotation=45, fontsize=8)
ax_area.set_ylabel('Суммарная вероятность', fontsize=10)
ax_area.set_title('Сводное распределение вероятностей сценариев', fontsize=10, fontweight='bold')
ax_area.axhline(0.5, color='black', linestyle='--', linewidth=0.8, alpha=0.4)
ax_area.spines[['top', 'right']].set_visible(False)

fig.suptitle(
    f'Сценарный анализ динамики рынка недвижимости (СММ + Монте-Карло)\n'
    f'Старт: {state_labels[start_state]} | {N_RUNS:,} симуляций | горизонт 3 года (12 кварталов)',
    fontsize=13, fontweight='bold', y=1.01
)

plt.savefig('../outputs/figures/scenario_analysis.png', dpi=150, bbox_inches='tight', facecolor='whitesmoke')
plt.show()
print("Saved: outputs/figures/scenario_analysis.png")

# ── Сводная таблица сценариев ──
rows = []
for name, mask, prob, _ in scenarios:
    path = rep_paths[name]
    rows.append({
        'Сценарий': name,
        'Вероятность': round(prob, 4),
        'Вероятность %': f'{prob:.1%}',
        'Доля кварталов в хор. состояниях (S4-S5)': round(float(np.mean(all_states[mask] >= 3)) if mask.sum() > 0 else 0, 3),
        'Доля кварталов в плох. состояниях (S1-S2)': round(float(np.mean(all_states[mask] <= 1)) if mask.sum() > 0 else 0, 3),
        'Конечное состояние (мода)': state_labels[int(np.bincount(final_state[mask]).argmax())] if mask.sum() > 0 else '-',
        'N симуляций': int(mask.sum()),
    })

df_scenarios = pd.DataFrame(rows)
df_scenarios.to_csv('../outputs/tables/scenario_summary.csv', index=False, encoding='utf-8-sig')
print(df_scenarios.to_string(index=False))
print(f"\nДоп. метрики:")
print(f"  P(достичь «Роста» хотя бы раз за {N_QUARTERS} кв.) = {p_ever_growth:.1%}")
print(f"  Среднее время первого достижения «Роста»           = Q{mean_first:.1f}")
