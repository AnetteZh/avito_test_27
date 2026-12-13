# -*- coding: utf-8 -*-
"""
Скрипт:
1. Загружает train.csv.gz и test.csv.gz по чанкам
2. Создаёт те же 10 текстовых признаков из query/title
3. Обучает CatBoostRanker на всех обучающих днях 0–4
   с зафиксированными лучшими гиперпараметрами.
4. Сохраняет модель и формирует submission.csv в порядке sample_submission.csv.

Запуск:
    pip install -U pandas numpy catboost
    python train_final_ranker.py

Файлы train.csv.gz, test.csv.gz и sample_submission.csv должны лежать
в той же папке, что и этот скрипт. pack_submission.py нужен отдельно
только для упаковки готового submission.csv.
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool


# НАСТРОЙКИ И ЗАФИКСИРОВАННЫЕ ГИПЕРПАРАМЕТРЫ

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.csv.gz"
TEST_PATH = BASE_DIR / "test.csv.gz"
SAMPLE_SUBMISSION_PATH = BASE_DIR / "sample_submission.csv"

OUTPUT_DIR = BASE_DIR / "ranker_final_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = OUTPUT_DIR / "catboost_ranker_final.cbm"
SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"
METADATA_PATH = OUTPUT_DIR / "model_metadata.json"

CHUNK_SIZE = 200_000
RANDOM_SEED = 42
TOP_K = 10

# Результат Optuna + expanding window.
# Финальная модель обучается на всех доступных обучающих днях [0, 1, 2, 3, 4].
BEST_PARAMS = {
    "depth": 9,
    "learning_rate": 0.07531095246904781,
    "l2_leaf_reg": 17.834531284022137,
    "random_strength": 0.41775331342616995,
}

# Число итераций, выбранное pipeline по результатам временной CV
FINAL_ITERATIONS = 484

# CatBoost categorical features
CAT_FEATURES = ["category", "location_id"]

# Те же 16 исходных признаков, что использовались при подборе
BASE_FEATURES = [
    "day",
    "category",
    "location_id",
    "price",
    "item_age_days",
    "pctr",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

# Те же 10 текстовых признаков, что использовались при подборе
TEXT_FEATURES = [
    "query_missing",
    "title_missing",
    "query_hidden",
    "title_hidden",
    "query_tokens_count",
    "title_tokens_count",
    "word_overlap",
    "query_coverage",
    "title_coverage",
    "token_jaccard",
]

FEATURES = BASE_FEATURES + TEXT_FEATURES
ID_COLUMNS = ["search_id", "item_id"]
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", flags=re.IGNORECASE)
HIDDEN_MARKER = "[скрыто]"

LOSS_FUNCTION = (
    "YetiRank:mode=NDCG;top=10;"
    "dcg_type=Base;dcg_denominator=LogPosition"
)
EVAL_METRIC = "NDCG:top=10;type=Base;denominator=LogPosition"

NUMERIC_FEATURES = [
    col for col in BASE_FEATURES if col not in CAT_FEATURES
]


# ЧТЕНИЕ И ПРЕДОБРАБОТКА ДАННЫХ


def required_columns(has_target: bool) -> List[str]:
    """Столбцы, необходимые для формирования всех признаков."""
    columns = [
        "search_id",
        "item_id",
        "day",
        "query",
        "title",
        "category",
        "location_id",
        "price",
        "item_age_days",
        "pctr",
        "user_known",
        "user_history_present",
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
        "user_logcat_view_share_7d",
        "user_item_hours_since_view",
        "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d",
    ]
    if has_target:
        columns.append("target")
    return columns


def add_text_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Создаёт 10 текстовых признаков. Логика совпадает с Optuna pipeline."""
    n_rows = len(frame)

    # Флаги пропусков рассчитываются до заполнения пустых значений.
    query_missing = frame["query"].isna().to_numpy(dtype=np.int8)
    title_missing = frame["title"].isna().to_numpy(dtype=np.int8)

    query_raw = frame["query"].fillna("").astype(str).str.lower()
    title_raw = frame["title"].fillna("").astype(str).str.lower()

    # Отмечаем наличие скрытого фрагмента.
    query_hidden = query_raw.str.contains(
        HIDDEN_MARKER, regex=False, na=False
    ).to_numpy(dtype=np.int8)
    title_hidden = title_raw.str.contains(
        HIDDEN_MARKER, regex=False, na=False
    ).to_numpy(dtype=np.int8)

    # Скрытый маркер не должен считаться обычным токеном.
    query_clean = query_raw.str.replace(HIDDEN_MARKER, " ", regex=False)
    title_clean = title_raw.str.replace(HIDDEN_MARKER, " ", regex=False)

    query_tokens = query_clean.str.findall(TOKEN_RE)
    title_tokens = title_clean.str.findall(TOKEN_RE)

    # Считаем количество УНИКАЛЬНЫХ токенов и их пересечение.
    stats = np.zeros((n_rows, 3), dtype=np.int32)
    for i, (q_tokens, t_tokens) in enumerate(zip(query_tokens, title_tokens)):
        q_set = set(q_tokens)
        t_set = set(t_tokens)
        stats[i, 0] = len(q_set)
        stats[i, 1] = len(t_set)
        stats[i, 2] = len(q_set.intersection(t_set))

    query_count = stats[:, 0].astype(np.float32)
    title_count = stats[:, 1].astype(np.float32)
    overlap = stats[:, 2].astype(np.float32)

    frame["query_missing"] = query_missing
    frame["title_missing"] = title_missing
    frame["query_hidden"] = query_hidden
    frame["title_hidden"] = title_hidden
    frame["query_tokens_count"] = query_count
    frame["title_tokens_count"] = title_count
    frame["word_overlap"] = overlap
    frame["query_coverage"] = overlap / np.maximum(query_count, 1.0)
    frame["title_coverage"] = overlap / np.maximum(title_count, 1.0)

    union = query_count + title_count - overlap
    frame["token_jaccard"] = overlap / np.maximum(union, 1.0)

    del query_raw, title_raw, query_clean, title_clean
    del query_tokens, title_tokens, stats
    return frame


def process_chunk(chunk: pd.DataFrame, has_target: bool) -> pd.DataFrame:
    """Приводит типы, создаёт текстовые признаки и оставляет нужные столбцы."""
    missing_columns = set(required_columns(has_target)) - set(chunk.columns)
    if missing_columns:
        raise ValueError(
            "В исходном файле отсутствуют обязательные столбцы: "
            f"{sorted(missing_columns)}"
        )

    # ID храним строками: нельзя терять ведущие нули.
    chunk["search_id"] = chunk["search_id"].astype("string")
    chunk["item_id"] = chunk["item_id"].astype("string")

    if chunk["search_id"].isna().any():
        raise ValueError("В search_id найдены пропуски.")
    if chunk["item_id"].isna().any():
        raise ValueError("В item_id найдены пропуски.")

    # Категориальные признаки CatBoost должны быть строками без NaN.
    for col in CAT_FEATURES:
        chunk[col] = (
            chunk[col]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

    # Числовые признаки приводим к float32 для экономии памяти.
    for col in NUMERIC_FEATURES:
        chunk[col] = pd.to_numeric(
            chunk[col], errors="coerce"
        ).astype("float32")

    if chunk["day"].isna().any():
        raise ValueError("В day есть пропуски или нечисловые значения.")
    chunk["day"] = chunk["day"].astype("int16")

    if has_target:
        chunk["target"] = pd.to_numeric(
            chunk["target"], errors="raise"
        ).astype("int8")
        unexpected_targets = (
            set(chunk["target"].dropna().unique()) - {0, 1, 3}
        )
        if unexpected_targets:
            raise ValueError(
                f"Обнаружены неожиданные значения target: {unexpected_targets}"
            )

    chunk = add_text_features(chunk)

    output_columns = ID_COLUMNS + FEATURES
    if has_target:
        output_columns.append("target")

    return chunk[output_columns].copy()


def load_dataset(path: Path, has_target: bool) -> pd.DataFrame:
    """Загружает большой CSV/GZ по чанкам и применяет одинаковую обработку."""
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")

    frames = []
    total_rows = 0

    print(f"\nЧитаю {path.name} ...")
    reader = pd.read_csv(
        path,
        usecols=required_columns(has_target),
        dtype={"search_id": "string", "item_id": "string"},
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        processed = process_chunk(chunk, has_target=has_target)
        total_rows += len(processed)
        frames.append(processed)
        print(
            f"  chunk {chunk_number}: {len(processed):,} строк; "
            f"всего {total_rows:,}"
        )
        del chunk, processed
        gc.collect()

    data = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    print(f"Размер датасета: {data.shape}")
    print("Дни:", sorted(data["day"].unique().tolist()))
    return data


# ПОДГОТОВКА ГРУПП И ФИНАЛЬНОЕ ОБУЧЕНИЕ


def prepare_training_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Оставляет активные выдачи и сортирует строки для группового обучения."""
    active_search_ids = data.loc[
        data["target"] > 0, "search_id"
    ].drop_duplicates()

    training_data = data.loc[
        data["search_id"].isin(active_search_ids)
    ].copy()
    del active_search_ids

    if training_data.empty:
        raise ValueError("После отбора активных выдач обучающая выборка пуста.")

    # Все строки одной выдачи должны находиться рядом для CatBoostRanker.
    training_data = training_data.sort_values(
        ["search_id", "item_id"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    return training_data


def train_final_model(train_data: pd.DataFrame) -> CatBoostRanker:
    """Обучает финальную модель на всех активных выдачах train."""
    training_data = prepare_training_frame(train_data)

    print("\nФинальная обучающая выборка:", training_data.shape)
    print("Активных выдач:", training_data["search_id"].nunique())
    print("Дни обучения:", sorted(training_data["day"].unique().tolist()))
    print("Гиперпараметры:", BEST_PARAMS)
    print("Количество итераций:", FINAL_ITERATIONS)

    train_pool = Pool(
        data=training_data[FEATURES],
        label=training_data["target"],
        group_id=training_data["search_id"].astype(str).to_numpy(),
        cat_features=CAT_FEATURES,
    )

    model = CatBoostRanker(
        iterations=FINAL_ITERATIONS,
        depth=BEST_PARAMS["depth"],
        learning_rate=BEST_PARAMS["learning_rate"],
        l2_leaf_reg=BEST_PARAMS["l2_leaf_reg"],
        random_strength=BEST_PARAMS["random_strength"],
        loss_function=LOSS_FUNCTION,
        eval_metric=EVAL_METRIC,
        random_seed=RANDOM_SEED,
        task_type="CPU",
        thread_count=-1,
        allow_writing_files=False,
        verbose=100,
    )

    model.fit(train_pool, verbose=100)
    model.save_model(MODEL_PATH)

    print(f"\nМодель сохранена: {MODEL_PATH}")

    metadata = {
        "model": "CatBoostRanker",
        "selection_scheme": "expanding window",
        "training_days": sorted(training_data["day"].unique().tolist()),
        "features": FEATURES,
        "categorical_features": CAT_FEATURES,
        "params": BEST_PARAMS,
        "iterations": FINAL_ITERATIONS,
        "random_seed": RANDOM_SEED,
        "loss_function": LOSS_FUNCTION,
        "eval_metric": EVAL_METRIC,
        "optuna_expanding_cv_ndcg_at_10": 0.29605938105865887,
        "day_4_check_ndcg_at_10": 0.29368152,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Метаданные сохранены: {METADATA_PATH}")

    del train_pool, training_data
    gc.collect()
    return model


# ПРЕДСКАЗАНИЯ И СОЗДАНИЕ SUBMISSION.CSV


def create_submission(
    model: CatBoostRanker,
    test_data: pd.DataFrame,
) -> None:
    """Считает score и возвращает пары в исходном порядке sample_submission."""
    print("\nПредсказываю score для test...")
    scores = np.asarray(model.predict(test_data[FEATURES]), dtype=np.float64)

    if len(scores) != len(test_data):
        raise ValueError("Количество прогнозов не совпадает с размером test.")
    if not np.isfinite(scores).all():
        raise ValueError("В прогнозах обнаружены NaN или бесконечные значения.")

    predictions = test_data[ID_COLUMNS].copy()
    predictions["score"] = scores

    sample = pd.read_csv(
        SAMPLE_SUBMISSION_PATH,
        dtype={"search_id": "string", "item_id": "string"},
        keep_default_na=False,
    )

    expected_columns = {"search_id", "item_id"}
    if not expected_columns.issubset(sample.columns):
        raise ValueError(
            "В sample_submission.csv должны быть search_id и item_id."
        )

    if sample.duplicated(ID_COLUMNS).any():
        raise ValueError("В sample_submission.csv есть повторяющиеся пары ID.")
    if predictions.duplicated(ID_COLUMNS).any():
        raise ValueError("В test.csv.gz есть повторяющиеся пары search_id/item_id.")

    # Проверяем, что test и sample содержат одинаковый набор пар.
    sample_keys = sample[ID_COLUMNS].drop_duplicates()
    prediction_keys = predictions[ID_COLUMNS].drop_duplicates()

    check = sample_keys.merge(
        prediction_keys,
        on=ID_COLUMNS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    unmatched = int((check["_merge"] != "both").sum())
    if unmatched:
        counts = check["_merge"].value_counts().to_dict()
        raise ValueError(
            "Наборы пар в test.csv.gz и sample_submission.csv различаются. "
            f"Число несовпадений: {unmatched}; детали: {counts}"
        )

    submission = sample[ID_COLUMNS].merge(
        predictions,
        on=ID_COLUMNS,
        how="left",
        sort=False,
        validate="one_to_one",
    )

    if submission["score"].isna().any():
        missing_count = int(submission["score"].isna().sum())
        raise ValueError(f"Не удалось получить score для {missing_count} строк.")
    if len(submission) != len(sample):
        raise ValueError("Количество строк submission не совпадает с sample.")

    submission.to_csv(SUBMISSION_PATH, index=False)

    print(f"\nSubmission сохранён: {SUBMISSION_PATH}")
    print("Размер submission:", submission.shape)
    print(submission.head(10).to_string(index=False))
    print("\nДля упаковки запустите:")
    print(
        "python pack_submission.py "
        "ranker_final_results/submission.csv "
        "--candidates test.csv.gz "
        "--output ranker_final_results/submission-top10.txt"
    )


# MAIN


def main() -> None:
    print("Версии библиотек:")
    print("pandas:", pd.__version__)
    print("numpy:", np.__version__)
    print("catboost:", __import__("catboost").__version__)

    for path in [TRAIN_PATH, TEST_PATH, SAMPLE_SUBMISSION_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"Не найден файл: {path}\n"
                "Положите train.csv.gz, test.csv.gz и sample_submission.csv "
                "рядом со скриптом."
            )

    # 1. Загружаем train и повторяем feature engineering из Optuna pipeline.
    train_data = load_dataset(TRAIN_PATH, has_target=True)

    train_days = sorted(train_data["day"].unique().tolist())
    if train_days != [0, 1, 2, 3, 4]:
        raise ValueError(
            "Ожидались обучающие дни [0, 1, 2, 3, 4], "
            f"но найдены {train_days}. Проверьте датасет."
        )

    # В каждой группе должен быть один день.
    days_per_search = train_data.groupby(
        "search_id", sort=False
    )["day"].nunique()
    if (days_per_search > 1).any():
        examples = days_per_search[days_per_search > 1].head(5).index.tolist()
        raise ValueError(
            "Обнаружены search_id, которые относятся к нескольким дням. "
            f"Примеры: {examples}"
        )
    del days_per_search
    gc.collect()

    print("\nРаспределение target:")
    print(train_data["target"].value_counts().sort_index())

    # 2. Обучаем финальную модель на всех обучающих днях 0–4.
    final_model = train_final_model(train_data)
    del train_data
    gc.collect()

    # 3. Загружаем test, строим те же признаки и формируем submission.
    test_data = load_dataset(TEST_PATH, has_target=False)
    create_submission(final_model, test_data)

    print("\nФинальное обучение и формирование submission завершены.")


if __name__ == "__main__":
    main()
