# -*- coding: utf-8 -*-
"""
Работа № 7 — независимое решение задачи работы № 6 (мой вариант для сравнения).

Задача: прогнозирование значительной задержки прибытия (ArrDelay >= 15)
по признакам, доступным ДО отправления.
Индивидуальный вариант 2 — сложность дерева решений (max_depth = 3, 6, 10).

Независимые решения, отличающие этот вариант от work_06.py:
  * RANDOM_STATE = 2024 (в работе № 6 — 42);
  * логистическая регрессия: solver="lbfgs", max_iter=2000 (в работе № 6 — liblinear);
  * при равном F1 выбирается МЕНЬШИЙ порог (в работе № 6 — больший);
  * лимиты выборки не применяются: 68 417 строк меньше 200 000 / 100 000 / 100 000.

Запуск:  python work_07.py
Вход:    ../data/processed/flights_2008_delay_analysis.parquet
Выход:   ../reports/work_07_*.csv
         ../figures/work_07_*.png
         ../models/work_07_delayed15_model.joblib
         ../models/work_07_delayed15_metadata.json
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

RANDOM_STATE = 2024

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


def show(obj):
    if hasattr(obj, "to_string"):
        print(obj.to_string())
    else:
        print(obj)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / name, dpi=160, bbox_inches="tight")
    plt.close()


print("=" * 70)
print("РАБОТА 7. ВЕРСИИ БИБЛИОТЕК")
print("=" * 70)
print("Python:", platform.python_version(), "| pandas:", pd.__version__,
      "| numpy:", np.__version__, "| sklearn:", sklearn.__version__)

# ----------------------------------------------------------------------
# 1. Данные
# ----------------------------------------------------------------------
df = pd.read_parquet(PROCESSED_DIR / "flights_2008_delay_analysis.parquet")
need = {"FlightDate", "UniqueCarrier", "Origin", "Dest", "CRSDepTime_Minutes",
        "Distance", "CRSElapsedTime", "ArrDelay", "Cancelled", "Diverted"}
miss = need - set(df.columns)
if miss:
    raise ValueError(f"Нет полей: {sorted(miss)}")

df = df.reset_index(drop=True)
df["SourceRowID"] = np.arange(len(df))
df["FlightDate"] = pd.to_datetime(df["FlightDate"], errors="coerce")
for c in ["ArrDelay", "CRSDepTime_Minutes", "Distance", "CRSElapsedTime"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

mask = (df["Cancelled"].eq(0) & df["Diverted"].eq(0)
        & np.isfinite(df["ArrDelay"]) & df["FlightDate"].notna())
md = df.loc[mask].copy()
md["TargetDelayed15"] = (md["ArrDelay"] >= 15).astype("int8")
print("=" * 70)
print("1. ДАННЫЕ")
print("=" * 70)
print("Строк в файле:", len(df), "| в моделировании:", len(md),
      "| полностью исключено:", int((~mask).sum()))
print("Доля положительного класса, %:", round(md["TargetDelayed15"].mean() * 100, 2))

# ----------------------------------------------------------------------
# 2. Признаки (только доступные до отправления)
# ----------------------------------------------------------------------
md["Month"] = md["FlightDate"].dt.month
md["DayOfWeek"] = md["FlightDate"].dt.day_of_week + 1

ok_min = md["CRSDepTime_Minutes"].between(0, 1439) & np.isfinite(md["CRSDepTime_Minutes"])
minutes = md["CRSDepTime_Minutes"].where(ok_min)
md["DepartureHourSin"] = np.sin(2 * np.pi * minutes / 1440)
md["DepartureHourCos"] = np.cos(2 * np.pi * minutes / 1440)

num_features = ["Distance", "CRSElapsedTime", "DepartureHourSin", "DepartureHourCos"]
cat_features = ["UniqueCarrier", "Origin", "Dest", "Month", "DayOfWeek"]
features = num_features + cat_features

for c in num_features:
    md[c] = pd.to_numeric(md[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
for c in ["Distance", "CRSElapsedTime"]:
    md.loc[md[c] <= 0, c] = np.nan
for c in cat_features:
    s = md[c].astype("string").str.strip().replace("", pd.NA)
    md[c] = s.astype(object).where(s.notna(), np.nan)

forbidden = {
    "ArrDelay", "DepDelay", "DepTime", "ArrTime", "ActualElapsedTime", "AirTime",
    "TaxiIn", "TaxiOut", "Cancelled", "Diverted", "CancellationCode",
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
    "ArrivalStatus", "DepartureStatus", "DelayChange", "DelayChangeDuringFlight",
    "RecoveredMinutes", "HasCriticalError", "HasQualityWarning",
    "TargetDelayed15", "SourceRowID",
}
if set(features) & forbidden:
    raise ValueError(f"Утечка: {set(features) & forbidden}")

print("=" * 70)
print("2. ПРИЗНАКИ")
print("=" * 70)
print("Числовые:", num_features)
print("Категориальные:", cat_features)

# ----------------------------------------------------------------------
# 3. Временное разделение (обучение / валидация / тест)
# ----------------------------------------------------------------------
train = md.loc[(md["FlightDate"] >= "2008-01-01") & (md["FlightDate"] < "2008-09-01")].copy()
valid = md.loc[(md["FlightDate"] >= "2008-09-01") & (md["FlightDate"] < "2008-11-01")].copy()
test = md.loc[(md["FlightDate"] >= "2008-11-01") & (md["FlightDate"] < "2009-01-01")].copy()

assert train["FlightDate"].max() < valid["FlightDate"].min()
assert valid["FlightDate"].max() < test["FlightDate"].min()
for nm, fr in [("train", train), ("valid", valid), ("test", test)]:
    if fr.empty or fr["TargetDelayed15"].nunique() < 2:
        raise ValueError(f"Проблемная выборка {nm}")

split_info = pd.DataFrame([
    {"split": nm, "rows": len(fr), "date_min": fr["FlightDate"].min().date(),
     "date_max": fr["FlightDate"].max().date(),
     "positive_percent": round(fr["TargetDelayed15"].mean() * 100, 2)}
    for nm, fr in [("train", train), ("valid", valid), ("test", test)]
])
print("=" * 70)
print("3. ВРЕМЕННОЕ РАЗДЕЛЕНИЕ")
print("=" * 70)
show(split_info)
split_info.to_csv(REPORT_DIR / "work_07_split_summary.csv", index=False)

X_train, y_train = train[features].copy(), train["TargetDelayed15"].copy()
X_valid, y_valid = valid[features].copy(), valid["TargetDelayed15"].copy()
X_test, y_test = test[features].copy(), test["TargetDelayed15"].copy()

miss_tbl = pd.DataFrame({
    "train_missing_percent": X_train.isna().mean() * 100,
    "valid_missing_percent": X_valid.isna().mean() * 100,
    "test_missing_percent": X_test.isna().mean() * 100,
})
miss_tbl.to_csv(REPORT_DIR / "work_07_feature_missingness.csv")

# ----------------------------------------------------------------------
# 4. Преобразователь и модели
# ----------------------------------------------------------------------
def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer([
        ("numeric", num_pipe, num_features),
        ("categorical", cat_pipe, cat_features),
    ], remainder="drop", sparse_threshold=1.0)


def make_model(clf):
    return Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])


models = {
    "dummy": make_model(DummyClassifier(strategy="prior")),
    "logistic": make_model(LogisticRegression(solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE)),
    "tree6": make_model(DecisionTreeClassifier(max_depth=6, min_samples_leaf=200, random_state=RANDOM_STATE)),
}


def score_binary(y_true, prob, threshold=0.5):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    two = np.unique(y).size == 2
    return {
        "n": len(y),
        "positive_percent": y.mean() * 100,
        "threshold": threshold,
        "predicted_positive_percent": pred.mean() * 100,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if two else np.nan,
        "average_precision": average_precision_score(y, p) if two else np.nan,
        "brier_score": brier_score_loss(y, p),
    }


# ----------------------------------------------------------------------
# 5. Обучение и валидация (порог 0.5)
# ----------------------------------------------------------------------
print("=" * 70)
print("5. ВАЛИДАЦИОННЫЕ МЕТРИКИ (порог 0.5)")
print("=" * 70)
val_proba = {}
val_rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_valid)[:, 1]
    val_proba[name] = prob
    val_rows.append({"model": name, **score_binary(y_valid, prob, 0.5)})
val_table = pd.DataFrame(val_rows)
show(val_table.sort_values("average_precision", ascending=False).round(4))
val_table.to_csv(REPORT_DIR / "work_07_validation_metrics.csv", index=False)

# ----------------------------------------------------------------------
# 6. Выбор модели и порога на валидации
# ----------------------------------------------------------------------
candidates = val_table.loc[val_table["model"] != "dummy"].sort_values(
    ["average_precision", "brier_score", "model"], ascending=[False, True, True]
)
best_name = str(candidates.iloc[0]["model"])
best_model = models[best_name]
best_val_prob = val_proba[best_name]

grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
thr_rows = []
for t in grid:
    m = score_binary(y_valid, best_val_prob, float(t))
    thr_rows.append({"threshold": float(t), "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "predicted_positive_percent": m["predicted_positive_percent"]})
thr_table = pd.DataFrame(thr_rows)
# при равном F1 выбираем МЕНЬШИЙ порог (отличие от work_06)
best_row = thr_table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
selected_thr = float(best_row["threshold"])
print("=" * 70)
print("6. ВЫБОР МОДЕЛИ И ПОРОГА")
print("=" * 70)
print("Выбранная модель:", best_name, "| порог:", selected_thr)
show(best_row.to_frame("value"))
thr_table.to_csv(REPORT_DIR / "work_07_validation_thresholds.csv", index=False)

plt.figure(figsize=(11, 5))
plt.plot(thr_table["threshold"], thr_table["precision"], label="Precision")
plt.plot(thr_table["threshold"], thr_table["recall"], label="Recall")
plt.plot(thr_table["threshold"], thr_table["f1"], label="F1")
plt.axvline(selected_thr, color="black", linestyle="--", label="Выбранный порог")
plt.xlabel("Порог вероятности")
plt.ylabel("Метрика")
plt.title("Выбор порога на валидации (работа 7)")
plt.legend()
plt.grid(alpha=0.3)
save_fig("work_07_validation_thresholds.png")

# ----------------------------------------------------------------------
# 7. Тестовая выборка
# ----------------------------------------------------------------------
print("=" * 70)
print("7. ТЕСТОВАЯ ВЫБОРКА")
print("=" * 70)
test_prob = best_model.predict_proba(X_test)[:, 1]
dummy_prob = models["dummy"].predict_proba(X_test)[:, 1]

test_rows = [
    {"configuration": "dummy_t0.5", **score_binary(y_test, dummy_prob, 0.5)},
    {"configuration": best_name + "_t0.5", **score_binary(y_test, test_prob, 0.5)},
    {"configuration": best_name + "_selected_t", **score_binary(y_test, test_prob, selected_thr)},
]
test_table = pd.DataFrame(test_rows)
show(test_table.round(4))
test_table.to_csv(REPORT_DIR / "work_07_test_metrics.csv", index=False)

pred = (test_prob >= selected_thr).astype(int)
cm = confusion_matrix(y_test, pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["< 15 мин", "≥ 15 мин"]).plot(
    ax=ax, colorbar=False, values_format="d")
ax.set_title(f"Матрица ошибок (работа 7, порог {selected_thr:.2f})")
ax.set_xlabel("Прогноз")
ax.set_ylabel("Факт")
save_fig("work_07_test_confusion_matrix.png")

# ROC / PR / калибровка
fpr, tpr, _ = roc_curve(y_test, test_prob)
prec_c, rec_c, _ = precision_recall_curve(y_test, test_prob)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(fpr, tpr, label=best_name)
axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set_title("ROC-кривая (тест)")
axes[0].set_xlabel("FPR")
axes[0].set_ylabel("TPR")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].plot(rec_c, prec_c, label=best_name)
axes[1].axhline(float(y_test.mean()), ls="--", color="gray")
axes[1].set_title("Precision–recall (тест)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)
save_fig("work_07_test_roc_pr.png")

obs, mp = calibration_curve(y_test, test_prob, n_bins=10, strategy="quantile")
plt.figure(figsize=(7, 6))
plt.plot(mp, obs, marker="o", label="модель")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("Средняя прогнозная вероятность")
plt.ylabel("Наблюдаемая доля задержек")
plt.title("Калибровка (тест)")
plt.legend()
plt.grid(alpha=0.3)
save_fig("work_07_test_calibration.png")

# ----------------------------------------------------------------------
# 8. Анализ ошибок по группам и неизвестные категории
# ----------------------------------------------------------------------
rep = test[["SourceRowID", "FlightDate", "UniqueCarrier", "Origin", "Dest", "TargetDelayed15"]].copy()
rep["PredictedProbability"] = test_prob
rep["PredictedClass"] = pred
rep["MonthNumber"] = rep["FlightDate"].dt.month

grp_rows = []
for gtype, col in [("month", "MonthNumber"), ("carrier", "UniqueCarrier"), ("origin", "Origin")]:
    for val, g in rep.groupby(col, dropna=False, observed=True):
        if len(g) < 500:
            continue
        grp_rows.append({"group_type": gtype, "group_value": str(val),
                         **score_binary(g["TargetDelayed15"], g["PredictedProbability"], selected_thr)})
grp_table = pd.DataFrame(grp_rows)
grp_table.to_csv(REPORT_DIR / "work_07_test_group_metrics.csv", index=False)
rep.to_csv(REPORT_DIR / "work_07_test_predictions.csv", index=False)

unseen_rows = []
for col in cat_features:
    known = set(X_train[col].dropna().unique())
    for sname, frame in [("valid", X_valid), ("test", X_test)]:
        nonmiss = frame[col].notna()
        unseen = nonmiss & ~frame[col].isin(known)
        unseen_rows.append({"feature": col, "split": sname,
                            "unseen_rows": int(unseen.sum()),
                            "unseen_percent": float(unseen.mean() * 100),
                            "unseen_values": ", ".join(sorted(frame.loc[unseen, col].astype(str).unique()))})
unseen_tbl = pd.DataFrame(unseen_rows)
unseen_tbl.to_csv(REPORT_DIR / "work_07_unseen_categories.csv", index=False)

# ----------------------------------------------------------------------
# 9. Сохранение модели и паспорта
# ----------------------------------------------------------------------
model_path = MODEL_DIR / "work_07_delayed15_model.joblib"
meta_path = MODEL_DIR / "work_07_delayed15_metadata.json"
joblib.dump(best_model, model_path)
meta = {
    "work": "work_07 (independent solution of work_06 task)",
    "task": "conditional_arrival_delay_ge_15",
    "target": "1 if ArrDelay >= 15 else 0",
    "prediction_moment": "before departure, scheduled info only",
    "model_name": best_name,
    "threshold": selected_thr,
    "model_selection_metric": "validation_average_precision",
    "threshold_selection_metric": "validation_f1_tie_smaller_threshold",
    "numeric_features": num_features,
    "categorical_features": cat_features,
    "train_period": ["2008-01-01", "2008-08-31"],
    "validation_period": ["2008-09-01", "2008-10-31"],
    "test_period": ["2008-11-01", "2008-12-31"],
    "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
    "random_state": RANDOM_STATE,
    "python": platform.python_version(), "pandas": pd.__version__,
    "numpy": np.__version__, "sklearn": sklearn.__version__,
}
with open(meta_path, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, ensure_ascii=False, indent=2)

restored = joblib.load(model_path)
np.testing.assert_allclose(restored.predict_proba(X_test.iloc[:100])[:, 1], test_prob[:100])
print("Модель сохранена и перезагружена без расхождений.")

# ----------------------------------------------------------------------
# 10. Вариант 2 — сложность дерева решений (3, 6, 10)
# ----------------------------------------------------------------------
print("=" * 70)
print("10. ВАРИАНТ 2 — СЛОЖНОСТЬ ДЕРЕВА РЕШЕНИЙ")
print("=" * 70)
tree_rows = []
tree_models = {}
for depth in [3, 6, 10]:
    tm = make_model(DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200, random_state=RANDOM_STATE))
    tm.fit(X_train, y_train)
    tr = score_binary(y_train, tm.predict_proba(X_train)[:, 1], 0.5)
    va = score_binary(y_valid, tm.predict_proba(X_valid)[:, 1], 0.5)
    tree_rows.append({
        "max_depth": depth, "min_samples_leaf": 200,
        "train_AP": tr["average_precision"], "valid_AP": va["average_precision"],
        "gap_AP": tr["average_precision"] - va["average_precision"],
        "train_ROC_AUC": tr["roc_auc"], "valid_ROC_AUC": va["roc_auc"],
        "train_Brier": tr["brier_score"], "valid_Brier": va["brier_score"],
        "train_accuracy": tr["accuracy"], "valid_accuracy": va["accuracy"],
        "train_F1": tr["f1"], "valid_F1": va["f1"],
    })
    tree_models[depth] = tm

tree_tbl = pd.DataFrame(tree_rows)
show(tree_tbl.round(4))
tree_tbl.to_csv(REPORT_DIR / "work_07_variant2_tree_depth.csv", index=False)

best_depth = int(tree_tbl.loc[tree_tbl["valid_AP"].idxmax(), "max_depth"])
print("Глубина по валидации (max valid_AP):", best_depth)

plt.figure(figsize=(8, 5))
plt.plot(tree_tbl["max_depth"], tree_tbl["train_AP"], marker="o", label="AP обучение")
plt.plot(tree_tbl["max_depth"], tree_tbl["valid_AP"], marker="s", label="AP валидация")
plt.xticks([3, 6, 10])
plt.xlabel("max_depth")
plt.ylabel("Average Precision")
plt.title("Работа 7: AP от глубины дерева решений")
plt.legend()
plt.grid(alpha=0.3)
save_fig("work_07_variant2_tree_depth.png")

vt_prob = tree_models[best_depth].predict_proba(X_test)[:, 1]
vt_row = pd.DataFrame([{"max_depth": best_depth, **score_binary(y_test, vt_prob, 0.5)}])
show(vt_row.round(4))
vt_row.to_csv(REPORT_DIR / "work_07_variant2_test.csv", index=False)

# ----------------------------------------------------------------------
# 11. Сводка ключевых метрик (для сравнения)
# ----------------------------------------------------------------------
summary = pd.DataFrame([{
    "best_model": best_name,
    "threshold": selected_thr,
    "test_precision": float(test_table.loc[test_table["configuration"].str.contains("selected_t"), "precision"].iloc[0]),
    "test_recall": float(test_table.loc[test_table["configuration"].str.contains("selected_t"), "recall"].iloc[0]),
    "test_f1": float(test_table.loc[test_table["configuration"].str.contains("selected_t"), "f1"].iloc[0]),
    "test_roc_auc": float(test_table.loc[test_table["configuration"].str.contains("selected_t"), "roc_auc"].iloc[0]),
    "test_average_precision": float(test_table.loc[test_table["configuration"].str.contains("selected_t"), "average_precision"].iloc[0]),
    "test_brier": float(test_table.loc[test_table["configuration"].str.contains("selected_t"), "brier_score"].iloc[0]),
    "best_tree_depth_by_valid_AP": best_depth,
}])
summary.to_csv(REPORT_DIR / "work_07_summary.csv", index=False, encoding="utf-8-sig")
show(summary.round(4))
print("[сохранено] work_07_*.csv / figures/work_07_*.png / models/work_07_*")
