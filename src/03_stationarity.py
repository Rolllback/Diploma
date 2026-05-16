import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from statsmodels.tsa.stattools import adfuller, kpss
warnings.filterwarnings('ignore')

df = pd.read_excel('../data/raw/data_for_diploma.xlsx',
                   sheet_name='Абсолют', index_col=0)


log_cols = list(dict.fromkeys([
    'Средняя номинальная ЗП',
    'Количество выданных кредитов',
    'Первичный рынок', 'Вторичный рынок',
    'Объем выданных ипотечных жилищных кредитов',
    'Первичный рынок2', 'Вторичный рынок3',
    'Объем просроченной задолженности по ипотечным кредитам, млрд рублей',
    'Средний размер платежа по ипотечным кредитам в России, рублей',
    'Средний размер платежа по ипотечным кредитам на первичном рынке, рублей',
    'Средний размер платежа по ипотечным кредитам на вторичном рынке, рублей',
    'Проданная площадь', 'Продажи не открыты',
    'Объемы привлеченных инвестиций', 'Средняя сумма кредита'
]))

df_log = df[log_cols].apply(np.log)
df_log_diff = df_log.diff(1)

double_diff_cols = [
    'Средняя номинальная ЗП',
    'Объем просроченной задолженности по ипотечным кредитам, млрд рублей',
    'Объем выданных ипотечных жилищных кредитов',
    'Вторичный рынок3',
]
for col in double_diff_cols:
    df_log_diff[col] = df_log[col].diff().diff()


diff_cols = ['Ключевая ставка, % годовых', 'Инфляция, % г/г']
df_diff = df[diff_cols].diff()


df_synth = pd.DataFrame(index=df.index)

df_synth['Долговая нагрузка'] = (
    df['Средний размер платежа по ипотечным кредитам в России, рублей']
    / df['Средняя номинальная ЗП']
)
df_synth['Доля первичного в кредитах'] = (
    df['Первичный рынок'] / df['Количество выданных кредитов']
)
df_synth['Доля первичного в объемах'] = (
    df['Первичный рынок2'] / df['Объем выданных ипотечных жилищных кредитов']
)
df_synth['LTV-прокси'] = (
    df['Средняя сумма кредита'] / (df['Стоимость 1 квадратного метра'] * 54)
)
df_synth['Доступность жилья (лет)'] = (
    df['Стоимость 1 квадратного метра'] * 50
) / (df['Средняя номинальная ЗП'] * 12)
df_synth['Коэффициент распроданности'] = (
    df['Проданная площадь'] / df['Всего площадей']
)

df_synth_diff = df_synth[['Долговая нагрузка', 'Доля первичного в кредитах',
                           'Доля первичного в объемах', 'LTV-прокси',
                           'Коэффициент распроданности']].diff()
df_synth_diff['Доступность жилья (лет)'] = df_synth['Доступность жилья (лет)'].diff().diff()


final_df = pd.concat([df_log_diff, df_diff, df_synth_diff], axis=1).dropna()

print(f"Размер final_df: {final_df.shape}")
print(final_df.columns.tolist())


def run_tests(series, name):
    s = series.dropna().values
    if isinstance(s, pd.DataFrame):
        s = s[:, 0]
    adf_p  = adfuller(s, autolag='AIC')[1]
    kpss_p = kpss(s, regression='c', nlags='auto')[1]
    adf_ok  = adf_p  < 0.05
    kpss_ok = kpss_p > 0.05
    if   adf_ok and kpss_ok:           verdict = 'Стационарен'
    elif not adf_ok and not kpss_ok:   verdict = 'Нестационарен'
    elif adf_ok and not kpss_ok:       verdict = 'Структурный сдвиг'
    else:                              verdict = 'Трендово-стацион.'
    return {
        'Признак':      name,
        'ADF p-value':  round(adf_p,  4),
        'ADF':          'Yes' if adf_ok  else 'No',
        'KPSS p-value': round(kpss_p, 4),
        'KPSS':         'Yes' if kpss_ok else 'No',
        'Вывод':        verdict
    }

results_final = pd.DataFrame([
    run_tests(final_df[col], col) for col in final_df.columns
])

print("\nФинальная проверка стационарности ")
print(results_final.to_string(index=False))

problematic = results_final[results_final['Вывод'] != 'Стационарен']
if len(problematic) == 0:
    print("\nВсе признаки стационарны — можно переходить к PCA")
else:
    print(f"\nПроблемных признаков: {len(problematic)}")
    print(problematic[['Признак', 'Вывод']].to_string(index=False))

results_final.to_excel('../data/processed/final_stationarity_check.xlsx', index=False)

# ── 6. ВИЗУАЛИЗАЦИЯ ──────────────────────────────────────────────────────────
def get_color(col):
    if col in log_cols:    return 'lightseagreen'
    elif col in diff_cols: return 'coral'
    else:                  return 'mediumpurple'

all_cols = list(final_df.columns)
ncols = 4
nrows = int(np.ceil(len(all_cols) / ncols))

fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(22, nrows * 3))
axes = axes.flatten()

for i, col in enumerate(all_cols):
    axes[i].plot(final_df.index, final_df[col], color=get_color(col), linewidth=1.2)
    axes[i].set_title(col, fontsize=7.5, pad=4)
    axes[i].tick_params(axis='x', labelsize=6.5, rotation=30)
    axes[i].tick_params(axis='y', labelsize=6.5)
    axes[i].axhline(0, color='gray', linewidth=0.5, linestyle='--')

for j in range(len(all_cols), len(axes)):
    axes[j].set_visible(False)

fig.suptitle(
    'Стационаризованные ряды  |  Бирюзовый — Δln  |  Оранжевый — Δ  |  Фиолетовый — синтетика',
    fontsize=12, y=1.01
)
plt.tight_layout()
plt.savefig('stationary_features.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"Всего признаков на графике: {len(all_cols)}")

# ── 7. ЭКСПОРТ В EXCEL ───────────────────────────────────────────────────────
with pd.ExcelWriter('../outputs/tables/final_df_stationary_and_description.xlsx', engine='openpyxl') as writer:
    final_df.to_excel(writer, sheet_name='final_df')
    results_final.to_excel(writer, sheet_name='Тесты стационарности', index=False)
    final_df.describe().round(4).to_excel(writer, sheet_name='Описательная статистика')

print("Сохранено в '../outputs/tables/final_df_stationary_and_description.xlsx'")
print(f"   Лист 1: final_df         — {final_df.shape[0]} строк x {final_df.shape[1]} признаков")
print(f"   Лист 2: Тесты            — {results_final.shape[0]} признаков")
print(f"   Лист 3: Статистика       — mean, std, min, max, quartiles")
