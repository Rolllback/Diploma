# housing-market-hmm

> **Применение методов скрытых марковских моделей и Монте-Карло для моделирования рынка жилой недвижимости Российской Федерации**

Выпускная квалификационная работа по направлению 01.03.02 «Прикладная математика и информатика».  
Автор: А. Шахворостов, Санкт-Петербург, 2026.

---

## Содержание

- [Обзор проекта](#обзор-проекта)
- [Структура проекта](#структура-проекта)
- [Пайплайн обработки данных](#пайплайн-обработки-данных)
- [Описание модулей](#описание-модулей)
- [Зависимости](#зависимости)

---

## Обзор проекта

Проект реализует **полный вычислительный пайплайн** для анализа и прогнозирования состояний рынка жилой недвижимости России. На основе квартальных данных за период **Q1 2021 — Q1 2026** строится скрытая марковская модель (HMM) с категориальными эмиссиями, которая распознаёт латентные рыночные режимы. Далее методом Монте-Карло (50 000 симуляций, горизонт 12 кварталов) формируется вероятностное распределение по пяти сценариям развития рынка на 2026–2028 годы.

---

## Структура проекта

```
housing-market-hmm/
├── data/
│   ├── raw/
│   │   ├── Data_for_diploma.xlsx            # исходные месячные данные (8 индикаторов)
│   │   └── monthly_for_diploma.xlsx         # месячные данные + скоринговая функция g
│   └── processed/
│       ├── data_quarterly.xlsx              # квартальные данные (выход 01)
│       ├── final_stationarity_check.xlsx    # результаты тестов ADF/KPSS (выход 03)
│       ├── final_data_for_pca.xlsx          # стационарные ряды + PCA (выход 04)
│       └── Dannye-dlia-diploma_result.xlsx  # относительные индексы + скоринг (выход 02)
│
├── src/
│   ├── 01_preprocess.py          # агрегация месячных данных в кварталы
│   ├── 02_scoring.py             # относительные индексы + скоринговая функция g
│   ├── 03_stationarity.py        # тесты ADF/KPSS, трансформация рядов, визуализация
│   ├── 04_pca.py                 # PCA: отбор числа компонент, нагрузки, Scree-plot
│   ├── 05_hmm_model_selection.py # подбор числа состояний HMM (AIC/BIC, m=2..5)
│   ├── 06_baum_welch.py          # обучение HMM алг. Баума–Велча (250 рестартов)
│   ├── 07_viterbi.py             # декодирование состояний алг. Витерби + визуализация
│   └── 08_monte_carlo.py         # Монте-Карло прогноз + сценарный анализ
│
├── outputs/
│   ├── figures/
│   │   ├── stationary_features.png      # графики стационарных рядов (выход 03)
│   │   ├── pca_scree.png                # Scree-plot PCA (выход 04)
│   │   ├── baum_welch_matrices.png      # тепловые карты A, B, π (выход 06)
│   │   ├── viterbi_history.png          # декодированные состояния Q1 2021–Q1 2026 (выход 07)
│   │   └── scenario_analysis.png        # визуализация 5 сценариев (выход 08)
│   └── tables/
│       ├── viterbi_history.csv          # таблица состояний по кварталам (выход 07)
│       ├── baum_welch_results.xlsx      # матрицы A, B, π после обучения (выход 06)
│       └── scenario_summary.csv         # сводная таблица сценариев (выход 08)
│
├── requirements.txt
└── README.md
```

---

## Пайплайн обработки данных

```
Data_for_diploma.xlsx
        │
        ├──► 01_preprocess.py  ──►  data_quarterly.xlsx
        │
        ├──► 03_stationarity.py ──►  final_stationarity_check.xlsx
        │                            stationary_features.png
        │
        └──► 04_pca.py  ──►  final_data_for_pca.xlsx
                              pca_scree.png

monthly_for_diploma.xlsx
        │
        └──► 02_scoring.py  ──►  Dannye-dlia-diploma_result.xlsx
                                        │
                    ┌───────────────────┤
                    │                   │
                    ▼                   ▼
     05_hmm_model_selection.py    06_baum_welch.py
     (AIC/BIC → консоль)          (250 рестартов EM)
                                        │
                                        ▼
                                   baum_welch_results.xlsx
                                   baum_welch_matrices.png
                                        │
                                        ▼
                                   07_viterbi.py
                                        │
                                        ▼
                                   viterbi_history.png / .csv
                                        │
                                        ▼
                                   08_monte_carlo.py
                                        │
                                        ▼
                              scenario_analysis.png
                              scenario_summary.csv
```

---

## Описание модулей

### `01_preprocess.py` — Предобработка данных

Читает исходные месячные данные из `Data_for_diploma.xlsx`.  
Агрегирует потоковые показатели (ипотечные выдачи, ввод жилья и др.) суммированием по кварталу (`.resample("QE").sum()`), а уровневые — усреднением (`.resample("QE").mean()`).

- **Вход:** `data/raw/Data_for_diploma.xlsx`
- **Выход:** `data/processed/data_quarterly.xlsx`

---

### `02_scoring.py` — Скоринговая функция

Вычисляет относительные индексы `i_k = x_t / x_{t-1}` для шести ключевых индикаторов.  
Формирует скоринговую функцию `g = f₁ · f₂ · f₃` и дискретизирует результат по 7 интервалам.

- **Вход:** `data/raw/monthly_for_diploma.xlsx`
- **Выход:** `data/processed/Dannye-dlia-diploma_result.xlsx`

---

### `03_stationarity.py` — Тестирование стационарности

Применяет логарифмирование и первые/вторые разности к исходным рядам.  
Проводит двухступенчатую процедуру верификации: **KPSS → ADF** (p < 0.05 по обоим тестам).  
Выводит цветные временные графики преобразованных рядов и сохраняет результаты тестов.

- **Вход:** `data/raw/Data_for_diploma.xlsx`
- **Выход:** `data/processed/final_stationarity_check.xlsx`, `outputs/tables/final_df_stationary_and_description.xlsx`, `outputs/figures/stationary_features.png`

---

### `04_pca.py` — Метод главных компонент

Стандартизирует стационарные ряды и применяет PCA.  
Строит Scree-plot (объяснённая + кумулятивная дисперсия) и выводит нагрузки топ-3 переменных для каждой из 5 компонент.  
Порог отбора: **80% объяснённой дисперсии → 5 PC (83,75%)**.

- **Вход:** `data/raw/Data_for_diploma.xlsx`
- **Выход:** `data/processed/final_data_for_pca.xlsx`, `outputs/figures/pca_scree.png`

---

### `05_hmm_model_selection.py` — Отбор числа состояний HMM

Обучает `CategoricalHMM` из `hmmlearn` при `m ∈ {2, 3, 4, 5}`.  
Вычисляет AIC и BIC для каждой модели и выводит сравнительную таблицу в консоль.  
Оптимальный выбор по BIC: **m = 5 состояний**.

- **Вход:** `data/processed/Dannye-dlia-diploma_result.xlsx`
- **Выход:** вывод AIC/BIC в консоль

---

### `06_baum_welch.py` — Обучение HMM (алгоритм Баума–Велча)

Запускает **250 случайных рестартов** с инициализацией матриц из распределения Дирихле.  
Каждый перезапуск: 500 итераций EM, `tol=1e-6`; сохраняется модель с максимальным log-likelihood.  
Переупорядочивает состояния по модальному значению эмиссий (от спада к росту).  
Строит тепловые карты матриц **A**, **B** и столбчатую диаграмму **π**.

- **Вход:** `data/processed/Dannye-dlia-diploma_result.xlsx`
- **Выход:** `outputs/figures/baum_welch_matrices.png`, `outputs/tables/baum_welch_results.xlsx`

---

### `07_viterbi.py` — Декодирование состояний (алгоритм Витерби)

Загружает матрицы A, B из экспертной спецификации.  
Применяет `model.predict()` (алгоритм Витерби) к наблюдаемой последовательности Q1 2021 – Q1 2026.  
Строит временной график декодированных состояний с цветовой кодировкой.

- **Вход:** `data/processed/Dannye-dlia-diploma_result.xlsx`
- **Выход:** `outputs/figures/viterbi_history.png`, `outputs/tables/viterbi_history.csv`

---

### `08_monte_carlo.py` — Монте-Карло и сценарный анализ

Инициализирует начальное распределение `p₀` алгоритмом Forward-Backward по историческим наблюдениям.  
Запускает **K = 50 000** симуляций на горизонте **H = 12 кварталов** (Q2 2026 – Q1 2029).  
Агрегирует траектории по 5 именованным сценариям и строит финальную визуализацию.

- **Вход:** `data/processed/Dannye-dlia-diploma_result.xlsx`
- **Выход:** `outputs/figures/scenario_analysis.png`, `outputs/tables/scenario_summary.csv`

---

## Зависимости

```
numpy
pandas
scipy
statsmodels       # ADF, KPSS
scikit-learn      # PCA, StandardScaler
hmmlearn          # CategoricalHMM, Baum–Welch, Viterbi, Forward-Backward
matplotlib
seaborn
openpyxl          # чтение/запись .xlsx
```

Установка:

```bash
pip install -r requirements.txt
```

Запуск скриптов последовательно из папки `src/`:

```bash
cd src
python 01_preprocess.py
python 02_scoring.py
python 03_stationarity.py
python 04_pca.py
python 05_hmm_model_selection.py
python 06_baum_welch.py
python 07_viterbi.py
python 08_monte_carlo.py
```

---

*Шахворостов А. — Санкт-Петербург, 2026*
