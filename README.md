# housing-market-hmm

Моделирование динамики рынка недвижимости России на основе скрытой марковской модели (HMM) и метода Монте-Карло.

## Структура проекта

```
housing-market-hmm/
├── data/
│   ├── raw/
│   │   ├── Data_for_diploma.xlsx        # исходные месячные данные
│   │   └── monthly_for_diploma.xlsx     # дата + скоринговая функция g (месячные)
│   └── processed/
│       ├── data_quarterly.xlsx          # квартальные данные (выход 01)
│       └── Dannye-dlia-diploma_result.xlsx  # относительные индексы + скоринг (выход 02)
│
├── src/
│   ├── 01_preprocess.py                 # агрегация месячных данных в кварталы
│   ├── 02_scoring.py                    # относительные индексы + скоринговая функция g
│   ├── 03_hmm_model_selection.py        # подбор числа состояний HMM по AIC/BIC
│   └── 04_monte_carlo.py                # Монте-Карло прогноз + сценарный анализ
│
├── outputs/
│   ├── figures/
│   │   └── scenario_analysis.png        # визуализация сценариев (выход 04)
│   └── tables/
│       └── scenario_summary.csv         # сводная таблица сценариев (выход 04)
│
├── requirements.txt
└── README.md
```

## Пайплайн

```
Data_for_diploma.xlsx
        │
        ▼
  01_preprocess.py  →  data_quarterly.xlsx
        │
        ▼
  02_scoring.py     →  Dannye-dlia-diploma_result.xlsx

monthly_for_diploma.xlsx
        │
        ▼
  03_hmm_model_selection.py  →  вывод AIC/BIC в консоль
  04_monte_carlo.py          →  scenario_analysis.png + scenario_summary.csv
```

## Установка зависимостей

```bash
pip install -r requirements.txt
```

## Запуск

Запускать скрипты последовательно из папки `src/`:

```bash
cd src
python 01_preprocess.py
python 02_scoring.py
python 03_hmm_model_selection.py
python 04_monte_carlo.py
```

## Описание модели

- **Скоринговая функция** `g = f1 · f2 · f3` агрегирует 6 ключевых индикаторов рынка в единый относительный индекс
- **HMM** с категориальными эмиссиями сравнивается при m = 2, 3, 4, 5 состояниях по критериям AIC и BIC
- **Монте-Карло** (50 000 симуляций, горизонт 12 кварталов) строит распределение вероятностей по 5 сценариям развития рынка
