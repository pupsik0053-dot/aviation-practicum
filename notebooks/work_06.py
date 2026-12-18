# -*- coding: utf-8 -*-
"""
Работа № 6. Прогнозирование значительной задержки прибытия по признакам,
известным до отправления.
Вариант 2 — Сложность дерева решений (9-й по кругу из 7 = вариант 2).

Запуск:  python work_06.py
Вход:    ../data/processed/flights_2008_delay_analysis.parquet
Выход:   ../reports/work_06_*.csv
         ../figures/work_06_*.png
         ../models/work_06_delayed15_model.joblib
         ../models/work_06_delayed15_metadata.json
"""

from pathlib import Path
import json
import platform

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve,
)
from sklearn.calibration import calibration_curve

RANDOM_STATE = 42

NOTEBOOK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = NOTEBOOK_DIR.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
FIGURE_DIR = PROJECT_DIR / "figures"
MODEL_DIR = PROJECT_DIR / "models"
for _d in (REPORT_DIR, FIGURE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.unicode_minus"] = False


def display(obj):
    if hasattr(obj, "to_string"):
        print(obj.to_string())
    else:
        print(obj)


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------
# Шаг 1. Импорт библиотек и настройка
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 1. ВЕРСИИ БИБЛИОТЕК")
print("=" * 70)
print("Python:", platform.python_version())
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("scikit-learn:", sklearn.__version__)

# ----------------------------------------------------------------------
# Шаг 2. Загрузка и контроль исходной выборки
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 2. ЗАГРУЗКА АНАЛИТИЧЕСКОЙ ВЫБОРКИ")
print("=" * 70)
source_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_delay_analysis.parquet")

required_columns = {
    "FlightDate", "UniqueCarrier", "Origin", "Dest",
    "CRSDepTime_Minutes", "Distance", "CRSElapsedTime",
    "ArrDelay", "Cancelled", "Diverted",
}
missing_columns = required_columns - set(source_df.columns)
if missing_columns:
    raise ValueError(f"Отсутствуют поля: {sorted(missing_columns)}")

source_df = source_df.reset_index(drop=True)
source_df["SourceRowID"] = np.arange(len(source_df))
source_df["FlightDate"] = pd.to_datetime(source_df["FlightDate"], errors="coerce")
for column in ["ArrDelay", "CRSDepTime_Minutes", "Distance", "CRSElapsedTime"]:
    source_df[column] = pd.to_numeric(source_df[column], errors="coerce")

finite_target = np.isfinite(source_df["ArrDelay"])
eligible_mask = (
    source_df["Cancelled"].eq(0)
    & source_df["Diverted"].eq(0)
    & finite_target
    & source_df["FlightDate"].notna()
)
model_df = source_df.loc[eligible_mask].copy()
if model_df.empty:
    raise ValueError("После отбора не осталось наблюдений.")

model_df["TargetDelayed15"] = (model_df["ArrDelay"] >= 15).astype("int8")

print("Исходных строк:", len(source_df))
print("Строк для моделирования:", len(model_df))
print("Дополнительно исключено:", int((~eligible_mask).sum()))
print("Доля положительного класса, %:", round(model_df["TargetDelayed15"].mean() * 100, 2))
del source_df

# ----------------------------------------------------------------------
# Шаг 3. Формирование разрешённых признаков
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 3. ПРИЗНАКИ МОДЕЛИ (только доступные до отправления)")
print("=" * 70)
model_df["Month"] = model_df["FlightDate"].dt.month
model_df["DayOfWeek"] = model_df["FlightDate"].dt.day_of_week + 1

valid_minutes = (
    model_df["CRSDepTime_Minutes"].between(0, 1439)
    & np.isfinite(model_df["CRSDepTime_Minutes"])
)
departure_minutes = model_df["CRSDepTime_Minutes"].where(valid_minutes)

model_df["DepartureHourSin"] = np.sin(2 * np.pi * departure_minutes / 1440)
model_df["DepartureHourCos"] = np.cos(2 * np.pi * departure_minutes / 1440)

numeric_features = ["Distance", "CRSElapsedTime", "DepartureHourSin", "DepartureHourCos"]
categorical_features = ["UniqueCarrier", "Origin", "Dest", "Month", "DayOfWeek"]
feature_columns = numeric_features + categorical_features

for column in numeric_features:
    model_df[column] = (
        pd.to_numeric(model_df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    )
for column in ["Distance", "CRSElapsedTime"]:
    model_df.loc[model_df[column] <= 0, column] = np.nan

for column in categorical_features:
    text = model_df[column].astype("string").str.strip().replace("", pd.NA)
    model_df[column] = text.astype(object).where(text.notna(), np.nan)

forbidden_features = {
    "ArrDelay", "DepDelay", "DepTime", "ArrTime",
    "ActualElapsedTime", "AirTime", "TaxiIn", "TaxiOut",
    "Cancelled", "Diverted", "CancellationCode",
    "CarrierDelay", "WeatherDelay", "NASDelay",
    "SecurityDelay", "LateAircraftDelay",
    "ArrivalStatus", "DepartureStatus",
    "DelayChange", "DelayChangeDuringFlight",
    "RecoveredMinutes", "HasCriticalError",
    "HasQualityWarning", "TargetDelayed15", "SourceRowID",
}
leakage_columns = set(feature_columns) & forbidden_features
if leakage_columns:
    raise ValueError(f"Обнаружены запрещённые признаки: {leakage_columns}")

display(model_df[feature_columns + ["TargetDelayed15"]].head())

features_table = pd.DataFrame([
    {"feature": "Distance", "type": "numeric", "meaning": "Расстояние по маршруту, мили", "available_before_departure": True},
    {"feature": "CRSElapsedTime", "type": "numeric", "meaning": "Плановая продолжительность, мин", "available_before_departure": True},
    {"feature": "DepartureHourSin", "type": "numeric", "meaning": "Синус циклического кодирования планового времени отправления", "available_before_departure": True},
    {"feature": "DepartureHourCos", "type": "numeric", "meaning": "Косинус циклического кодирования планового времени отправления", "available_before_departure": True},
    {"feature": "UniqueCarrier", "type": "categorical", "meaning": "Перевозчик", "available_before_departure": True},
    {"feature": "Origin", "type": "categorical", "meaning": "Аэропорт отправления", "available_before_departure": True},
    {"feature": "Dest", "type": "categorical", "meaning": "Аэропорт назначения", "available_before_departure": True},
    {"feature": "Month", "type": "categorical", "meaning": "Месяц (календарь)", "available_before_departure": True},
    {"feature": "DayOfWeek", "type": "categorical", "meaning": "День недели (календарь)", "available_before_departure": True},
])
features_table.to_csv(REPORT_DIR / "work_06_features.csv", index=False, encoding="utf-8-sig")

# ----------------------------------------------------------------------
# Шаг 4. Временное разделение
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 4. ВРЕМЕННОЕ РАЗДЕЛЕНИЕ")
print("=" * 70)
train_start = pd.Timestamp("2008-01-01")
valid_start = pd.Timestamp("2008-09-01")
test_start = pd.Timestamp("2008-11-01")
period_end = pd.Timestamp("2009-01-01")

train_full = model_df.loc[(model_df["FlightDate"] >= train_start) & (model_df["FlightDate"] < valid_start)].copy()
valid_full = model_df.loc[(model_df["FlightDate"] >= valid_start) & (model_df["FlightDate"] < test_start)].copy()
test_full = model_df.loc[(model_df["FlightDate"] >= test_start) & (model_df["FlightDate"] < period_end)].copy()

outside_period_count = len(model_df) - len(train_full) - len(valid_full) - len(test_full)
print("Строк вне заданного периода:", outside_period_count)

for name, frame in [("train", train_full), ("validation", valid_full), ("test", test_full)]:
    if frame.empty:
        raise ValueError(f"Выборка {name} пуста. Проверьте календарный охват исходного файла.")
    if frame["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"В выборке {name} отсутствует один из классов.")

assert train_full["FlightDate"].max() < valid_full["FlightDate"].min()
assert valid_full["FlightDate"].max() < test_full["FlightDate"].min()
print("Периоды не пересекаются; размеры: train =", len(train_full), ", valid =", len(valid_full), ", test =", len(test_full))

# ----------------------------------------------------------------------
# Шаг 5. Ограничение вычислительного объёма
# ----------------------------------------------------------------------
TRAIN_LIMIT = 200_000
VALID_LIMIT = 100_000
TEST_LIMIT = 100_000


def sample_period(frame, limit, random_state):
    if limit is None or len(frame) <= limit:
        return frame.copy()
    return frame.sample(n=limit, random_state=random_state).sort_values(["FlightDate", "SourceRowID"]).copy()


train_df = sample_period(train_full, TRAIN_LIMIT, RANDOM_STATE)
valid_df = sample_period(valid_full, VALID_LIMIT, RANDOM_STATE + 1)
test_df = sample_period(test_full, TEST_LIMIT, RANDOM_STATE + 2)

split_rows = []
for name, full, used in [("train", train_full, train_df), ("validation", valid_full, valid_df), ("test", test_full, test_df)]:
    if used["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"После выборки в {name} отсутствует один из классов.")
    split_rows.append({
        "split": name,
        "n_available": len(full),
        "n_used": len(used),
        "date_min": used["FlightDate"].min(),
        "date_max": used["FlightDate"].max(),
        "positive_percent_available": full["TargetDelayed15"].mean() * 100,
        "positive_percent_used": used["TargetDelayed15"].mean() * 100,
    })
split_summary = pd.DataFrame(split_rows)
print("=" * 70)
print("ШАГ 5. ВРЕМЕННОЕ РАЗДЕЛЕНИЕ И ДОЛИ КЛАССОВ")
print("=" * 70)
split_summary_display = split_summary.copy()
split_summary_display["date_min"] = split_summary_display["date_min"].astype(str)
split_summary_display["date_max"] = split_summary_display["date_max"].astype(str)
display(split_summary_display.round(2))
split_summary.to_csv(REPORT_DIR / "work_06_split_summary.csv", index=False)
del train_full, valid_full, test_full, model_df

# ----------------------------------------------------------------------
# Шаг 6. Матрицы признаков и целевой переменной
# ----------------------------------------------------------------------
X_train = train_df[feature_columns].copy()
y_train = train_df["TargetDelayed15"].copy()
X_valid = valid_df[feature_columns].copy()
y_valid = valid_df["TargetDelayed15"].copy()
X_test = test_df[feature_columns].copy()
y_test = test_df["TargetDelayed15"].copy()

empty_train_numeric = [c for c in numeric_features if X_train[c].notna().sum() == 0]
if empty_train_numeric:
    raise ValueError(f"В обучении полностью отсутствуют числовые признаки: {empty_train_numeric}")

missing_report = pd.DataFrame({
    "train_missing_percent": X_train.isna().mean() * 100,
    "valid_missing_percent": X_valid.isna().mean() * 100,
    "test_missing_percent": X_test.isna().mean() * 100,
})
print("=" * 70)
print("ШАГ 6. ПРОПУСКИ ВО ВХОДНЫХ ПРИЗНАКАХ, %")
print("=" * 70)
display(missing_report.round(2))
missing_report.to_csv(REPORT_DIR / "work_06_feature_missingness.csv")

# ----------------------------------------------------------------------
# Шаг 7. Преобразователь и модели
# ----------------------------------------------------------------------
def make_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


models = {
    "dummy_prior": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DummyClassifier(strategy="prior")),
    ]),
    "logistic_regression": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", LogisticRegression(solver="liblinear", max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "decision_tree": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(max_depth=6, min_samples_leaf=200, random_state=RANDOM_STATE)),
    ]),
}

# ----------------------------------------------------------------------
# Шаг 8. Функция оценки качества, обучение и валидация
# ----------------------------------------------------------------------
def evaluate_probabilities(y_true, probabilities, threshold=0.5):
    y_array = np.asarray(y_true, dtype=int)
    p_array = np.asarray(probabilities, dtype=float)
    predictions = (p_array >= threshold).astype(int)

    if len(y_array) != len(p_array):
        raise ValueError("Длины целевой переменной и прогнозов различаются.")
    if not np.isfinite(p_array).all():
        raise ValueError("Прогнозы содержат NaN или бесконечность.")
    if ((p_array < 0) | (p_array > 1)).any():
        raise ValueError("Вероятности должны находиться в [0, 1].")

    has_two_classes = np.unique(y_array).size == 2
    return {
        "n": len(y_array),
        "positive_percent": y_array.mean() * 100,
        "threshold": threshold,
        "predicted_positive_percent": predictions.mean() * 100,
        "accuracy": accuracy_score(y_array, predictions),
        "precision": precision_score(y_array, predictions, zero_division=0),
        "recall": recall_score(y_array, predictions, zero_division=0),
        "f1": f1_score(y_array, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_array, p_array) if has_two_classes else np.nan,
        "average_precision": average_precision_score(y_array, p_array) if has_two_classes else np.nan,
        "brier_score": brier_score_loss(y_array, p_array),
    }


print("=" * 70)
print("ШАГ 8. ОБУЧЕНИЕ МОДЕЛЕЙ И ВАЛИДАЦИОННЫЕ МЕТРИКИ (порог 0.5)")
print("=" * 70)
validation_probabilities = {}
validation_rows = []
for name, model in models.items():
    print("Обучение:", name)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_valid)[:, 1]
    validation_probabilities[name] = probabilities
    metrics = evaluate_probabilities(y_valid, probabilities, threshold=0.5)
    validation_rows.append({"model": name, **metrics})

validation_table = pd.DataFrame(validation_rows)
display(validation_table.sort_values("average_precision", ascending=False).round(4))
validation_table.to_csv(REPORT_DIR / "work_06_validation_metrics.csv", index=False)

# ----------------------------------------------------------------------
# Шаг 9. Выбор обученной модели и порога на валидации
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 9. ВЫБОР МОДЕЛИ И ПОРОГА НА ВАЛИДАЦИИ")
print("=" * 70)
candidate_table = validation_table.loc[validation_table["model"] != "dummy_prior"].sort_values(
    ["average_precision", "brier_score", "model"], ascending=[False, True, True]
)
best_model_name = candidate_table.iloc[0]["model"]
best_model = models[best_model_name]
best_valid_probabilities = validation_probabilities[best_model_name]

threshold_grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
threshold_rows = []
for threshold in threshold_grid:
    metrics = evaluate_probabilities(y_valid, best_valid_probabilities, threshold=float(threshold))
    threshold_rows.append({
        "threshold": float(threshold),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "predicted_positive_percent": metrics["predicted_positive_percent"],
    })
threshold_table = pd.DataFrame(threshold_rows)
best_threshold_row = threshold_table.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
selected_threshold = float(best_threshold_row["threshold"])

print("Выбранная модель:", best_model_name)
print("Выбранный порог:", selected_threshold)
display(best_threshold_row.to_frame("value"))
threshold_table.to_csv(REPORT_DIR / "work_06_validation_thresholds.csv", index=False)

plt.figure(figsize=(11, 5))
plt.plot(threshold_table["threshold"], threshold_table["precision"], label="Precision")
plt.plot(threshold_table["threshold"], threshold_table["recall"], label="Recall")
plt.plot(threshold_table["threshold"], threshold_table["f1"], label="F1")
plt.axvline(selected_threshold, color="black", linestyle="--", label="Выбранный порог")
plt.xlabel("Порог вероятности")
plt.ylabel("Значение метрики")
plt.title("Выбор порога на валидационной выборке")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_06_validation_thresholds.png")

# ----------------------------------------------------------------------
# Шаг 10. Итоговая проверка на тестовой выборке
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 10. ТЕСТОВАЯ ВЫБОРКА")
print("=" * 70)
test_probabilities = best_model.predict_proba(X_test)[:, 1]
dummy_test_probabilities = models["dummy_prior"].predict_proba(X_test)[:, 1]

test_rows = []
for label, probabilities, threshold in [
    ("dummy_prior_t0.5", dummy_test_probabilities, 0.5),
    (best_model_name + "_t0.5", test_probabilities, 0.5),
    (best_model_name + "_selected_threshold", test_probabilities, selected_threshold),
]:
    test_rows.append({"model_configuration": label, **evaluate_probabilities(y_test, probabilities, threshold=threshold)})
test_table = pd.DataFrame(test_rows)
display(test_table.round(4))
test_table.to_csv(REPORT_DIR / "work_06_test_metrics.csv", index=False)

test_predictions = (test_probabilities >= selected_threshold).astype(int)
matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Задержка < 15 мин", "Задержка ≥ 15 мин"]).plot(
    ax=ax, colorbar=False, values_format="d"
)
ax.set_title(f"Тестовая матрица ошибок, порог {selected_threshold:.2f}")
ax.set_xlabel("Прогноз модели")
ax.set_ylabel("Фактический класс")
save_figure("work_06_test_confusion_matrix.png")

# ----------------------------------------------------------------------
# Шаг 11. ROC-, PR-кривые и калибровка
# ----------------------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, test_probabilities)
precision_values, recall_values, _ = precision_recall_curve(y_test, test_probabilities)
test_prevalence = float(y_test.mean())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(fpr, tpr, label=best_model_name)
axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Постоянный прогноз")
axes[0].set_title("ROC-кривая на тестовой выборке")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].plot(recall_values, precision_values, label=best_model_name)
axes[1].axhline(test_prevalence, linestyle="--", color="gray", label="Доля положительного класса")
axes[1].set_title("Precision–recall-кривая на тестовой выборке")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)
save_figure("work_06_test_roc_pr.png")

observed_fraction, mean_predicted_probability = calibration_curve(
    y_test, test_probabilities, n_bins=10, strategy="quantile"
)
plt.figure(figsize=(7, 6))
plt.plot(mean_predicted_probability, observed_fraction, marker="o", label="Модель")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Идеальное соответствие")
plt.xlabel("Средняя прогнозируемая вероятность в группе")
plt.ylabel("Наблюдаемая доля задержек в группе")
plt.title("Диагностический график калибровки на тесте")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_06_test_calibration.png")

# ----------------------------------------------------------------------
# Шаг 12. Анализ ошибок по группам
# ----------------------------------------------------------------------
prediction_report = test_df[["SourceRowID", "FlightDate", "UniqueCarrier", "Origin", "Dest", "TargetDelayed15"]].copy()
prediction_report["PredictedProbability"] = test_probabilities
prediction_report["PredictedClass"] = test_predictions
prediction_report["IsError"] = prediction_report["PredictedClass"] != prediction_report["TargetDelayed15"]
prediction_report["MonthNumber"] = prediction_report["FlightDate"].dt.month

group_error_rows = []
for group_type, column in [("month", "MonthNumber"), ("carrier", "UniqueCarrier"), ("origin", "Origin")]:
    for group_value, group in prediction_report.groupby(column, dropna=False, observed=True):
        if len(group) < 500:
            continue
        group_metrics = evaluate_probabilities(group["TargetDelayed15"], group["PredictedProbability"], threshold=selected_threshold)
        group_error_rows.append({"group_type": group_type, "group_value": str(group_value), **group_metrics})
group_error_table = pd.DataFrame(group_error_rows)
print("=" * 70)
print("ШАГ 12. КАЧЕСТВО МОДЕЛИ ПО ГРУППАМ (группы >= 500 рейсов)")
print("=" * 70)
display(group_error_table.round(4))
prediction_report.to_csv(REPORT_DIR / "work_06_test_predictions.csv", index=False)
group_error_table.to_csv(REPORT_DIR / "work_06_test_group_metrics.csv", index=False)

# ----------------------------------------------------------------------
# Шаг 13. Неизвестные категории
# ----------------------------------------------------------------------
unseen_rows = []
for column in categorical_features:
    known_categories = set(X_train[column].dropna().unique())
    for split_name, frame in [("validation", X_valid), ("test", X_test)]:
        nonmissing = frame[column].notna()
        unseen = nonmissing & ~frame[column].isin(known_categories)
        unseen_rows.append({
            "feature": column,
            "split": split_name,
            "unseen_rows": int(unseen.sum()),
            "unseen_percent": float(unseen.mean() * 100),
            "unseen_values": ", ".join(sorted(frame.loc[unseen, column].astype(str).unique().tolist())),
        })
unseen_table = pd.DataFrame(unseen_rows)
print("=" * 70)
print("ШАГ 13. НЕИЗВЕСТНЫЕ КАТЕГОРИИ (валидация/тест)")
print("=" * 70)
display(unseen_table.round(2))
unseen_table.to_csv(REPORT_DIR / "work_06_unseen_categories.csv", index=False)

# ----------------------------------------------------------------------
# Шаг 14. Сохранение модели и паспорта эксперимента
# ----------------------------------------------------------------------
model_path = MODEL_DIR / "work_06_delayed15_model.joblib"
metadata_path = MODEL_DIR / "work_06_delayed15_metadata.json"
joblib.dump(best_model, model_path)

metadata = {
    "task": "conditional_arrival_delay_ge_15",
    "target_definition": "1 if ArrDelay >= 15; otherwise 0",
    "population": "Completed non-diverted flights with known arrival delay; inherits selection rules of works 3 and 4",
    "prediction_moment": "Before departure, using scheduled information only",
    "source_file": "flights_2008_delay_analysis.parquet",
    "model_name": best_model_name,
    "threshold": selected_threshold,
    "model_selection_metric": "validation_average_precision",
    "threshold_selection_metric": "validation_f1",
    "feature_columns": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "train_period": ["2008-01-01", "2008-08-31"],
    "validation_period": ["2008-09-01", "2008-10-31"],
    "test_period": ["2008-11-01", "2008-12-31"],
    "sample_limits": {"train": TRAIN_LIMIT, "validation": VALID_LIMIT, "test": TEST_LIMIT},
    "sample_sizes": {"train": len(train_df), "validation": len(valid_df), "test": len(test_df)},
    "random_state": RANDOM_STATE,
    "python_version": platform.python_version(),
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "sklearn_version": sklearn.__version__,
}
with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, ensure_ascii=False, indent=2)

restored_model = joblib.load(model_path)
check_size = min(100, len(X_test))
restored_probabilities = restored_model.predict_proba(X_test.iloc[:check_size])[:, 1]
np.testing.assert_allclose(restored_probabilities, test_probabilities[:check_size])
print("=" * 70)
print("ШАГ 14. СОХРАНЕНИЕ МОДЕЛИ")
print("=" * 70)
print("Модель сохранена:", model_path.name)
print("Паспорт эксперимента сохранён:", metadata_path.name)
print("Проверка повторной загрузки пройдена.")

# ======================================================================
# ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ — Вариант 2 «Сложность дерева решений»
# ======================================================================
print("=" * 70)
print("ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ (Вариант 2) — СЛОЖНОСТЬ ДЕРЕВА РЕШЕНИЙ")
print("=" * 70)

variant_depths = [3, 6, 10]
variant_rows = []
variant_models = {}

for depth in variant_depths:
    variant_tree = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200, random_state=RANDOM_STATE)),
    ])
    variant_tree.fit(X_train, y_train)
    train_prob = variant_tree.predict_proba(X_train)[:, 1]
    valid_prob = variant_tree.predict_proba(X_valid)[:, 1]
    train_metrics = evaluate_probabilities(y_train, train_prob, threshold=0.5)
    valid_metrics = evaluate_probabilities(y_valid, valid_prob, threshold=0.5)
    variant_rows.append({
        "max_depth": depth,
        "min_samples_leaf": 200,
        "train_AP": train_metrics["average_precision"],
        "validation_AP": valid_metrics["average_precision"],
        "gap_AP": train_metrics["average_precision"] - valid_metrics["average_precision"],
        "train_ROC_AUC": train_metrics["roc_auc"],
        "validation_ROC_AUC": valid_metrics["roc_auc"],
        "train_Brier": train_metrics["brier_score"],
        "validation_Brier": valid_metrics["brier_score"],
        "train_accuracy": train_metrics["accuracy"],
        "validation_accuracy": valid_metrics["accuracy"],
        "train_F1": train_metrics["f1"],
        "validation_F1": valid_metrics["f1"],
    })
    variant_models[depth] = variant_tree

variant_table = pd.DataFrame(variant_rows)
display(variant_table.round(4))
variant_table.to_csv(REPORT_DIR / "work_06_variant2_tree_depth.csv", index=False)

best_depth = int(variant_table.loc[variant_table["validation_AP"].idxmax(), "max_depth"])
print("Глубина, выбранная по валидации (максимум validation_AP):", best_depth)

# График: AP на обучении и валидации от глубины
plt.figure(figsize=(8, 5))
plt.plot(variant_table["max_depth"], variant_table["train_AP"], marker="o", label="AP на обучении")
plt.plot(variant_table["max_depth"], variant_table["validation_AP"], marker="s", label="AP на валидации")
plt.xticks(variant_depths)
plt.title("Зависимость Average Precision от глубины дерева решений")
plt.xlabel("max_depth")
plt.ylabel("Average Precision")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_06_variant2_tree_depth.png")

# Итоговая проверка выбранной глубины на тесте
selected_variant_model = variant_models[best_depth]
variant_test_prob = selected_variant_model.predict_proba(X_test)[:, 1]
variant_test_metrics = evaluate_probabilities(y_test, variant_test_prob, threshold=0.5)
variant_test_row = pd.DataFrame([{"max_depth": best_depth, **variant_test_metrics}])
display(variant_test_row.round(4))
variant_test_row.to_csv(REPORT_DIR / "work_06_variant2_test.csv", index=False)

print("\nПризнаки переобучения: разрыв train_AP − validation_AP растёт с ростом max_depth.")
print("[сохранено] work_06_*.csv, figures/work_06_*.png, models/work_06_delayed15_model.joblib, metadata.json")
