# nlp_project

## Файлы RuSentNE

Данные и бейзлайн взяты из [официального репозитория RuSentNE-2023](https://github.com/dialogue-evaluation/RuSentNE-evaluation).
TODO: добавиить прошлые лучшие техники и их результаты

| Файл в `data/rusentne/` | Строк | Назначение |
|---|---:|---|
| `train_data.csv` | 6 637 | Обучение |
| `validation_data_labeled.csv` | 2 845 | Локальная оценка по эталонным меткам |
| `validation_data.csv` | 2 845 | Валидация с пустой колонкой `label` |
| `final_data.csv` | 1 947 | Финальный тест без эталонных меток |

В `baselines/rusentne/` лежат оригинальные материалы организаторов, включая README и лицензию.

- `baseline.ipynb` ожидает файлы `train.tsv`, `dev.tsv`, `test.tsv`. Перед запуском нужно адаптировать загрузку данных к форматам и путям проекта.
- `baseline_submission.zip` содержит `baseline_results.txt` с 2 845 предсказаниями для валидации.

## Чтение данных из корня проекта

В файлах с расширением `.csv` разделителем служит табуляция.

```python
import pandas as pd

df = pd.read_csv(
    "data/rusentne/validation_data_labeled.csv",
    sep="\t",
)
```


## Оценка по метрике соревнования

```python
from sklearn.metrics import f1_score

score = f1_score(
    y_true,
    y_pred,
    labels=[-1, 1],
    average="macro",
    zero_division=0,
)
```

Но мы и обычные macro F1 считаем.




# Данные 

Скорее всего используем val только как val, а не как дополнительный train.
