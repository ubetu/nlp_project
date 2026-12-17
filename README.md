# nlp_project

## Файлы RuSentNE

Данные и бейзлайн взяты из [официального репозитория RuSentNE-2023](https://github.com/dialogue-evaluation/RuSentNE-evaluation).

[Текущий конкурс на CodaBench](https://www.codabench.org/competitions/18623/) · [Анализ решений и метрик](ANALYSIS.md) · [Статья организаторов](RuSentNE-2023.pdf)

Проверить метрики из архива бейзлайна и пересечения выборок можно из корня проекта командой `uv run python scripts/check_rusentne.py`.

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

## FRIDA Decisions V2 — zero-shot, few-shot и дообучение

Из корня проекта с Python 3.12:

```bash
uv run --python 3.12 --no-dev --extra frida python baselines/rusentne/frida_zeroshot.py
```

При первом запуске Transformers скачает [FRIDA-Decisions-V2-1.8B](https://huggingface.co/ai-forever/FRIDA-Decisions-V2-1.8B) и выполнит код модели из закреплённой ревизии. Для быстрой проверки можно добавить `--limit 16`, такой запуск не перезаписывает результаты. Размер пакета задаётся через `--batch-size` в числе сущностей.

Каждая строка валидации — отдельный запрос `choice`. Границы целевой сущности отмечаем тегами `<target>...</target>` по символьным позициям. В E0, E1 и E1b используем один промпт без демонстраций и выбираем класс с максимальной вероятностью. Метки нужны только для оценки.

По умолчанию E0 сохраняет `validation.tsv` и `metrics.json` в `baselines/rusentne/frida_zeroshot/`. Добавьте `--experiment e1` для запуска с уточнённой инструкцией. Для повтора сущности в вопросе укажите `--experiment e1b`. Результаты и настройки сохраняются в `baselines/rusentne/frida_e1/` и `baselines/rusentne/frida_e1b/` соответственно. [Промпты и разбор ошибок](FRIDA.md). Поле `row_id` — индекс строки исходной валидации с нуля. В матрице ошибок строки соответствуют истинным меткам, столбцы — предсказанным, порядок классов `[-1, 0, 1]`.

На 2 845 строках validation, в процентах:

| Модель | F1-PN | Macro F1 по трём классам |
|---|---:|---:|
| Организаторы (`baseline_submission.zip`) | 44.32 | 57.89 |
| FRIDA-Decisions-V2-1.8B zero-shot (MPS, batch size 16) | 34.66 | 50.79 |
| FRIDA-Decisions-V2-1.8B E1 (MPS, batch size 16) | 40.21 | 54.09 |
| FRIDA-Decisions-V2-1.8B E1b (MPS, batch size 16) | 43.78 | 56.63 |
| FRIDA E2 (E1b с весами классов по train) | 47.55 | 57.31 |
| FRIDA E3 fixed (3 примера) | 39.17 | 53.31 |
| FRIDA E3 dynamic (3 примера по E5) | 46.23 | 57.67 |
| FRIDA E3b fixed (свои веса) | 45.77 | 55.82 |
| FRIDA E3b dynamic (свои веса) | 48.39 | 58.29 |
| FRIDA E3c (E5 + BM25, λ = 8) | 45.46 | 57.05 |
| FRIDA E3c (E5 + BM25, λ = 8, свои веса) | 47.37 | 57.71 |
| FRIDA E5a (обучение головы) | 53.62 | 64.83 |
| FRIDA E5a + E5d (голова и веса классов) | 57.80 | 66.68 |
| FRIDA E8 (совместная MLP с LayerNorm) | 57.94 | 67.78 |
| FRIDA E8 (та же MLP с весами классов) | 59.81 | 67.97 |
| E9d (FRIDA + TextCNN по ruRoBERTa) | 59.18 | 68.64 |
| E9d (с весами) | **59.87** | 68.67 |
| E9e (E9d с расстояниями до цели) | 59.53 | **68.92** |
| E9e (с весами) | 59.36 | 68.27 |

В E2 подобрали веса классов на train. [Результаты, график и команды для повторения E2](FRIDA.md#e2--подбор-весов-классов). Для повторного поиска достаточно сохранённых вероятностей E1b.

В E3 сравнили три фиксированных примера (`--experiment e3_fixed`) с подбором по сходству через multilingual-e5-base (`--experiment e3_dynamic`). [Результаты E3 и команды запуска](FRIDA.md#e3--фиксированные-примеры-и-поиск-по-сходству).

В [E3b](FRIDA.md#e3b--индивидуальные-веса-для-few-shot) подобрали веса отдельно для fixed и dynamic на train. Скрипт FRIDA по умолчанию кеширует общий префикс с выравниванием по 64 токена. Для исходного режима используйте `--no-prefix-cache`.

В [E3c](FRIDA.md#e3c--гибридный-поиск-e5-и-bm25) объединили выдачу E5 и BM25 через RRF (`--experiment e3c_hybrid`).

В [E5a](FRIDA.md#e5a--обучение-головы-и-подбор-весов) обучили голову FRIDA на замороженных признаках. Веса классов подобрали по отложенным фолдам train. [E5b с LoRA](FRIDA_E5B_HANDOFF.md) пока проверяем на фолдах train.

В [E8](FRIDA.md#e8--новые-головы-frida) сравнили шесть голов на кешированных признаках FRIDA. На validation у MLP с LayerNorm и весами классов F1-PN вырос на 2,00 п. п. относительно E5a с весами.

В [E9d и E9e](FRIDA.md#e9d-и-e9e--frida-и-textcnn) добавили TextCNN по кешированным токенным эмбеддингам ruRoBERTa. В таблице приведён основной прогон (seed 42). В [трёх повторах](baselines/rusentne/frida_e9/seeds.tsv) средний F1-PN с весами составил 59,59 для E8, 59,55 для E9d и 59,30 для E9e.
