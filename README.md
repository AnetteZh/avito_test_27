# Финальное обучение CatBoostRanker

## Файлы в папке

Положите рядом друг с другом:

- `train_final_ranker.py` - скрипт финального обучения;
- `train.csv.gz` - обучающие данные;
- `test.csv.gz` - тестовые данные;
- `sample_submission.csv` - шаблон ответа;
- `pack_submission.py`- скрипт упаковки ответа от организаторов.

## Установка библиотек

```bash
pip install -U pandas numpy catboost
```


## Запуск обучения и формирования прогноза

```bash
python train_final_ranker.py
```

Скрипт самостоятельно:

1. читает `train.csv.gz` чанками;
2. обрабатывает числовые и категориальные признаки;
3. рассчитывает 10 текстовых признаков из `query` и `title`;
4. обучает CatBoostRanker на всех днях 0-4;
5. сохраняет модель и формирует `submission.csv`.

Используются найденные параметры expanding window:

- `depth = 9`;
- `learning_rate = 0.07531095246904781`;
- `l2_leaf_reg = 17.834531284022137`;
- `random_strength = 0.41775331342616995`;
- `iterations = 484`;
- `random_seed = 42`.

## Результаты

После выполнения появится папка `ranker_final_results`:

- `catboost_ranker_final.cbm` - обученная модель;
- `model_metadata.json` - параметры, признаки и сохранённые результаты CV;
- `submission.csv` - прогноз с колонками `search_id,item_id,score`.

## Упаковка для отправки

Из папки проекта выполните:

```bash
python pack_submission.py ranker_final_results/submission.csv --candidates test.csv.gz --output ranker_final_results/submission-top10.txt
```


Важно: файл `submission.csv` находится в `ranker_final_results`, а не в корне проекта. Поэтому в команде упаковки нужно указывать именно этот путь.
