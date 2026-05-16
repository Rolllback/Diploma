import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.tsa.stattools import adfuller, kpss

df = pd.read_excel('../data/raw/Data_for_diploma.xlsx',
                   sheet_name='Абсолют', index_col=0)


log_cols = list(dict.fromkeys([
    'Объем выданных ипотечных жилищных кредитов',
    'Объем просроченной задолженности по ипотечным кредитам, млрд рублей',
    'Объемы привлеченных инвестиций', 'Средняя сумма кредита'
]))

df_log = df[log_cols].apply(np.log)
df_log_diff = df_log.diff(1)

double_diff_cols = [
    'Объем выданных ипотечных жилищных кредитов',
    'Объем просроченной задолженности по ипотечным кредитам, млрд рублей',
    'Средняя сумма кредита'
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
df_synth['Коэффициент распроданности'] = (
    df['Проданная площадь'] / df['Всего площадей']
)
df_synth['Доступность жилья (лет)'] = (
    df['Стоимость 1 квадратного метра'] * 50
) / (df['Средняя номинальная ЗП'] * 12)

df_synth_diff = df_synth[['Долговая нагрузка', 'Доля первичного в кредитах',
                           'Доля первичного в объемах', 'LTV-прокси',
                           'Коэффициент распроданности']].diff()
df_synth_diff['Доступность жилья (лет)'] = df_synth['Доступность жилья (лет)'].diff().diff()

final_df = pd.concat([df_log_diff, df_diff, df_synth_diff], axis=1).dropna()
print(f"Размер final_df: {final_df.shape}")


def run_tests(series, name):
    s = series.dropna().values
    adf_p  = adfuller(s, autolag='AIC')[1]
    kpss_p = kpss(s, regression='c', nlags='auto')[1]
    adf_ok  = adf_p  < 0.05
    kpss_ok = kpss_p > 0.05
    if   adf_ok and kpss_ok:         verdict = 'Стационарен'
    elif not adf_ok and not kpss_ok: verdict = 'Нестационарен'
    elif adf_ok and not kpss_ok:     verdict = 'Структурный сдвиг'
    else:                            verdict = 'Трендово-стацион.'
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
print(results_final.to_string(index=False))


with pd.ExcelWriter('../outputs/tables/final_data_for_pca.xlsx', engine='openpyxl') as writer:
    final_df.to_excel(writer, sheet_name='Данные для PCA')
    results_final.to_excel(writer, sheet_name='Тесты стационарности', index=False)
    final_df.describe().round(4).to_excel(writer, sheet_name='Описательная статистика')
    df_synth.to_excel(writer, sheet_name='Синтетика исходная')

print(f"   Лист 1: Данные для PCA            — {final_df.shape[0]} строк x {final_df.shape[1]} признаков")
print(f"   Лист 2: Тесты стационарности      — {results_final.shape[0]} признаков")
print(f"   Лист 3: Описательная статистика   — mean, std, min, max, quartiles")
print(f"   Лист 4: Синтетика исходная        — значения до Δ (для интерпретации)")


scaler = StandardScaler()
X_scaled = scaler.fit_transform(final_df)

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained  = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)
n_components = final_df.shape[1]

pca_summary = pd.DataFrame({
    'Компонента':       [f'PC{i+1}' for i in range(n_components)],
    'Собств. значение': pca.explained_variance_.round(4),
    'Дисперсия, %':     (explained  * 100).round(2),
    'Кумулятивная, %':  (cumulative * 100).round(2),
})
print("\nPCA: объяснённая дисперсия")
print(pca_summary.to_string(index=False))

n_80 = np.argmax(cumulative >= 0.80) + 1
n_90 = np.argmax(cumulative >= 0.90) + 1
print(f"\n  Компонент для 80% дисперсии: {n_80}")
print(f"  Компонент для 90% дисперсии: {n_90}")

loadings = pd.DataFrame(
    pca.components_.T,
    index=final_df.columns,
    columns=[f'PC{i+1}' for i in range(n_components)]
).round(4)


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(range(1, n_components+1), explained * 100, color='steelblue')
axes[0].plot(range(1, n_components+1), explained * 100, 'o-', color='white', linewidth=1.5)
axes[0].axvline(n_80, color='dimgray',       linestyle='--', linewidth=1.2, label=f'80% -> PC{n_80}')
axes[0].axvline(n_90, color='lightslategray',linestyle='--', linewidth=1.2, label=f'90% -> PC{n_90}')
axes[0].set_xlabel('Номер компоненты')
axes[0].set_ylabel('Объяснённая дисперсия, %')
axes[0].set_title('"Правило локтя"')
axes[0].legend()

axes[1].plot(range(1, n_components+1), cumulative * 100, 'o-', color='steelblue', linewidth=2)
axes[1].axhline(80, color='dimgray',        linestyle='--', linewidth=1, label='80%')
axes[1].axhline(90, color='lightslategray', linestyle='--', linewidth=1, label='90%')
axes[1].set_xlabel('Число компонент')
axes[1].set_ylabel('Кумулятивная дисперсия, %')
axes[1].set_title('Кумулятивная объяснённая дисперсия')
axes[1].legend()

plt.tight_layout()
plt.savefig('pca_scree.png', dpi=150, bbox_inches='tight')
plt.show()


pca_scores = pd.DataFrame(
    X_pca,
    index=final_df.index,
    columns=[f'PC{i+1}' for i in range(n_components)]
)

with pd.ExcelWriter('../outputs/tables/final_data_for_pca.xlsx', engine='openpyxl',
                    mode='a', if_sheet_exists='replace') as writer:
    pca_summary.to_excel(writer, sheet_name='PCA дисперсия', index=False)
    loadings.to_excel(writer, sheet_name='PCA нагрузки')
    pca_scores.to_excel(writer, sheet_name='PCA проекции')

print(f"   Лист PCA дисперсия  — {n_components} компонент")
print(f"   Лист PCA нагрузки   — веса признаков на каждую компоненту")
print(f"   Лист PCA проекции   — {pca_scores.shape[0]} строк x {n_components} компонент (вход для HMM)")


for i in range(5):
    top = loadings[f'PC{i+1}'].abs().nlargest(3)
    print(f"\nPC{i+1} ({explained[i]*100:.1f}%):")
    for feat, val in top.items():
        sign = '+' if loadings[f'PC{i+1}'][feat] > 0 else '-'
        print(f"  {sign}{val:.3f}  {feat}")
