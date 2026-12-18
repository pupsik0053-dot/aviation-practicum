# -*- coding: utf-8 -*-
"""
Работа № 4. Описательный статистический анализ задержек авиарейсов.
Вариант 9 — Анализ ранних прибытий (9-й по кругу из 10 = вариант 9).

Запуск:  python work_04.py
Вход:    ../data/processed/flights_2008_analysis_sample.parquet
Выход:   ../data/processed/flights_2008_delay_analysis.parquet
         ../reports/work_04_*.csv
         ../figures/work_04_*.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.unicode_minus"] = False


def display(obj):
    if hasattr(obj, "to_string"):
        print(obj.to_string())
    else:
        print(obj)


NOTEBOOK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = NOTEBOOK_DIR.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"
FIGURE_DIR = PROJECT_DIR / "figures"
for _d in (PROCESSED_DIR, REPORT_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------
# Загрузка аналитической выборки (результат работы № 3)
# ----------------------------------------------------------------------
analysis_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_analysis_sample.parquet")
print("=" * 70)
print("ЗАГРУЗКА АНАЛИТИЧЕСКОЙ ВЫБОРКИ")
print("=" * 70)
print("Размер аналитической выборки:", analysis_df.shape)
display(analysis_df.head())

# ----------------------------------------------------------------------
# Шаг 1. Проверка аналитической выборки
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 1. Проверка аналитической выборки")
print("=" * 70)
display(analysis_df[["Cancelled", "Diverted"]].value_counts(dropna=False))
display(analysis_df[["DepDelay", "ArrDelay"]].isna().sum())
print(analysis_df[["DepDelay", "ArrDelay"]].dtypes)

# ----------------------------------------------------------------------
# Шаг 2. Основные описательные статистики
# ----------------------------------------------------------------------
delay_columns = ["DepDelay", "ArrDelay"]
print("=" * 70)
print("ШАГ 2. ОПИСАТЕЛЬНЫЕ СТАТИСТИКИ")
print("=" * 70)
basic_statistics = analysis_df[delay_columns].describe(
    percentiles=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
).T
display(basic_statistics.round(2))

extended_statistics = pd.DataFrame(index=delay_columns)
extended_statistics["count"] = analysis_df[delay_columns].count()
extended_statistics["mean"] = analysis_df[delay_columns].mean()
extended_statistics["median"] = analysis_df[delay_columns].median()
extended_statistics["variance"] = analysis_df[delay_columns].var()
extended_statistics["std"] = analysis_df[delay_columns].std()
extended_statistics["minimum"] = analysis_df[delay_columns].min()
extended_statistics["maximum"] = analysis_df[delay_columns].max()
extended_statistics["q25"] = analysis_df[delay_columns].quantile(0.25)
extended_statistics["q75"] = analysis_df[delay_columns].quantile(0.75)
extended_statistics["iqr"] = extended_statistics["q75"] - extended_statistics["q25"]
extended_statistics["skewness"] = analysis_df[delay_columns].skew()
display(extended_statistics.round(2))

# ----------------------------------------------------------------------
# Шаг 3. Доли ранних, своевременных и задержанных рейсов
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 3. КЛАССИФИКАЦИЯ ЗАДЕРЖЕК")
print("=" * 70)


def classify_delay(value):
    if pd.isna(value):
        return pd.NA
    if value < 0:
        return "Раньше расписания"
    if value < 15:
        return "От 0 до 14 минут"
    if value < 60:
        return "От 15 до 59 минут"
    if value < 180:
        return "От 60 до 179 минут"
    return "180 минут и более"


analysis_df["DepartureStatus"] = analysis_df["DepDelay"].apply(classify_delay)
analysis_df["ArrivalStatus"] = analysis_df["ArrDelay"].apply(classify_delay)


def category_summary(series):
    count = series.value_counts(dropna=False)
    share = series.value_counts(normalize=True, dropna=False) * 100
    return pd.DataFrame({"count": count, "share_percent": share})


departure_status_summary = category_summary(analysis_df["DepartureStatus"])
arrival_status_summary = category_summary(analysis_df["ArrivalStatus"])
print("\nСтатус отправления:")
display(departure_status_summary.round(2))
print("\nСтатус прибытия:")
display(arrival_status_summary.round(2))

# ----------------------------------------------------------------------
# Шаг 4. Доли для нескольких порогов
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 4. ДОЛИ ЗАДЕРЖЕК ДЛЯ РАЗЛИЧНЫХ ПОРОГОВ")
print("=" * 70)
thresholds = [0, 15, 30, 60, 120, 180]
threshold_results = []
for threshold in thresholds:
    threshold_results.append({
        "threshold_minutes": threshold,
        "departure_count": int((analysis_df["DepDelay"] >= threshold).sum()),
        "departure_share_percent": float((analysis_df["DepDelay"] >= threshold).mean() * 100),
        "arrival_count": int((analysis_df["ArrDelay"] >= threshold).sum()),
        "arrival_share_percent": float((analysis_df["ArrDelay"] >= threshold).mean() * 100),
    })
threshold_table = pd.DataFrame(threshold_results)
display(threshold_table.round(2))

# ----------------------------------------------------------------------
# Шаг 5. Гистограмма задержки отправления
# ----------------------------------------------------------------------
plt.figure(figsize=(11, 5))
plt.hist(analysis_df["DepDelay"], bins=100, color="steelblue", edgecolor="white")
plt.title("Распределение задержки отправления")
plt.xlabel("Задержка отправления, мин")
plt.ylabel("Число рейсов")
plt.grid(alpha=0.3)
save_figure("work_04_dep_delay_hist_full.png")

dep_low = analysis_df["DepDelay"].quantile(0.01)
dep_high = analysis_df["DepDelay"].quantile(0.99)
dep_central = analysis_df.loc[analysis_df["DepDelay"].between(dep_low, dep_high), "DepDelay"]

plt.figure(figsize=(11, 5))
plt.hist(dep_central, bins=80, color="steelblue", edgecolor="white")
plt.axvline(analysis_df["DepDelay"].mean(), color="red", linestyle="--", linewidth=2, label="Среднее")
plt.axvline(analysis_df["DepDelay"].median(), color="black", linestyle="-", linewidth=2, label="Медиана")
plt.title("Центральные 98% распределения задержки отправления")
plt.xlabel("Задержка отправления, мин")
plt.ylabel("Число рейсов")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_04_dep_delay_hist_central.png")

# ----------------------------------------------------------------------
# Шаг 6. Гистограмма задержки прибытия
# ----------------------------------------------------------------------
arr_low = analysis_df["ArrDelay"].quantile(0.01)
arr_high = analysis_df["ArrDelay"].quantile(0.99)
arr_central = analysis_df.loc[analysis_df["ArrDelay"].between(arr_low, arr_high), "ArrDelay"]

plt.figure(figsize=(11, 5))
plt.hist(arr_central, bins=80, color="darkorange", edgecolor="white")
plt.axvline(analysis_df["ArrDelay"].mean(), color="red", linestyle="--", linewidth=2, label="Среднее")
plt.axvline(analysis_df["ArrDelay"].median(), color="black", linestyle="-", linewidth=2, label="Медиана")
plt.axvline(15, color="darkgreen", linestyle=":", linewidth=2, label="Порог 15 минут")
plt.title("Центральные 98% распределения задержки прибытия")
plt.xlabel("Задержка прибытия, мин")
plt.ylabel("Число рейсов")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_04_arr_delay_hist_central.png")

# ----------------------------------------------------------------------
# Шаг 7. Сравнение распределений отправления и прибытия
# ----------------------------------------------------------------------
comparison_low = min(analysis_df["DepDelay"].quantile(0.01), analysis_df["ArrDelay"].quantile(0.01))
comparison_high = max(analysis_df["DepDelay"].quantile(0.99), analysis_df["ArrDelay"].quantile(0.99))
plot_sample = analysis_df.loc[
    analysis_df["DepDelay"].between(comparison_low, comparison_high)
    & analysis_df["ArrDelay"].between(comparison_low, comparison_high)
]

plt.figure(figsize=(11, 5))
plt.hist(plot_sample["DepDelay"], bins=80, alpha=0.55, label="Задержка отправления", color="steelblue")
plt.hist(plot_sample["ArrDelay"], bins=80, alpha=0.55, label="Задержка прибытия", color="darkorange")
plt.title("Сравнение распределений задержки отправления и прибытия")
plt.xlabel("Задержка, мин")
plt.ylabel("Число рейсов")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_04_delay_comparison.png")

# ----------------------------------------------------------------------
# Шаг 8. Диаграммы размаха (boxplot)
# ----------------------------------------------------------------------
plt.figure(figsize=(9, 5))
plt.boxplot(
    [analysis_df["DepDelay"].dropna(), analysis_df["ArrDelay"].dropna()],
    tick_labels=["Отправление", "Прибытие"],
    showfliers=False,
)
plt.title("Задержки отправления и прибытия без отображения отдельных выбросов")
plt.ylabel("Задержка, мин")
plt.grid(axis="y", alpha=0.3)
save_figure("work_04_boxplot_no_outliers.png")

plt.figure(figsize=(9, 5))
plt.boxplot(
    [analysis_df["DepDelay"].dropna(), analysis_df["ArrDelay"].dropna()],
    tick_labels=["Отправление", "Прибытие"],
    showfliers=True,
)
plt.title("Полный boxplot задержек отправления и прибытия")
plt.ylabel("Задержка, мин")
plt.grid(axis="y", alpha=0.3)
save_figure("work_04_boxplot_full.png")

# ----------------------------------------------------------------------
# Шаг 9. Статистические выбросы методом IQR
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 9. ВЫБРОСЫ МЕТОДОМ IQR (ArrDelay)")
print("=" * 70)
q1 = analysis_df["ArrDelay"].quantile(0.25)
q3 = analysis_df["ArrDelay"].quantile(0.75)
iqr = q3 - q1
lower_iqr_bound = q1 - 1.5 * iqr
upper_iqr_bound = q3 + 1.5 * iqr
print("Первый квартиль:", q1)
print("Третий квартиль:", q3)
print("Межквартильный размах:", iqr)
print("Нижняя граница:", lower_iqr_bound)
print("Верхняя граница:", upper_iqr_bound)

analysis_df["ArrDelayIQRFlag"] = (
    (analysis_df["ArrDelay"] < lower_iqr_bound) | (analysis_df["ArrDelay"] > upper_iqr_bound)
)
iqr_outlier_count = int(analysis_df["ArrDelayIQRFlag"].sum())
iqr_outlier_share = float(analysis_df["ArrDelayIQRFlag"].mean() * 100)
print("Число статистических выбросов:", iqr_outlier_count)
print(f"Доля статистических выбросов: {iqr_outlier_share:.2f}%")

# ----------------------------------------------------------------------
# Шаг 10. Экстремальные задержки
# ----------------------------------------------------------------------
extreme_columns = [
    "FlightDate", "UniqueCarrier", "FlightNum", "TailNum", "Origin", "Dest",
    "CRSDepTime", "DepTime", "DepDelay", "CRSArrTime", "ArrTime", "ArrDelay",
    "ActualElapsedTime", "CRSElapsedTime", "CarrierDelay", "WeatherDelay",
    "NASDelay", "SecurityDelay", "LateAircraftDelay",
]
available_extreme_columns = [c for c in extreme_columns if c in analysis_df.columns]

largest_arrival_delays = (
    analysis_df.sort_values("ArrDelay", ascending=False)[available_extreme_columns].head(20)
)
earliest_arrivals = (
    analysis_df.sort_values("ArrDelay", ascending=True)[available_extreme_columns].head(20)
)
print("=" * 70)
print("ШАГ 10. ТОП-20 НАИБОЛЬШИХ ЗАДЕРЖЕК ПРИБЫТИЯ")
print("=" * 70)
display(largest_arrival_delays)
print("=" * 70)
print("ШАГ 10. ТОП-20 НАИБОЛЕЕ РАННИХ ПРИБЫТИЙ")
print("=" * 70)
display(earliest_arrivals)

# ----------------------------------------------------------------------
# Шаг 11. Изменение задержки между отправлением и прибытием
# ----------------------------------------------------------------------
analysis_df["DelayChange"] = analysis_df["ArrDelay"] - analysis_df["DepDelay"]
print("=" * 70)
print("ШАГ 11. ИЗМЕНЕНИЕ ЗАДЕРЖКИ (ArrDelay − DepDelay)")
print("=" * 70)
delay_change_statistics = analysis_df["DelayChange"].describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
)
display(delay_change_statistics.round(2))


def classify_delay_change(value):
    if pd.isna(value):
        return pd.NA
    if value < 0:
        return "Задержка уменьшилась"
    if value > 0:
        return "Задержка увеличилась"
    return "Без изменения"


analysis_df["DelayChangeStatus"] = analysis_df["DelayChange"].apply(classify_delay_change)
delay_change_summary = category_summary(analysis_df["DelayChangeStatus"])
display(delay_change_summary.round(2))

change_low = analysis_df["DelayChange"].quantile(0.01)
change_high = analysis_df["DelayChange"].quantile(0.99)
delay_change_central = analysis_df.loc[
    analysis_df["DelayChange"].between(change_low, change_high), "DelayChange"
]

plt.figure(figsize=(11, 5))
plt.hist(delay_change_central, bins=80, color="mediumpurple", edgecolor="white")
plt.axvline(0, color="black", linestyle="--", linewidth=2)
plt.title("Изменение задержки между отправлением и прибытием (центральные 98%)")
plt.xlabel("ArrDelay − DepDelay, мин")
plt.ylabel("Число рейсов")
plt.grid(alpha=0.3)
save_figure("work_04_delay_change_hist.png")

# ----------------------------------------------------------------------
# Шаг 12. Связь задержки отправления и прибытия
# ----------------------------------------------------------------------
sample_size = min(50_000, len(analysis_df))
scatter_sample = analysis_df.sample(n=sample_size, random_state=42)

plt.figure(figsize=(8, 7))
plt.scatter(scatter_sample["DepDelay"], scatter_sample["ArrDelay"], alpha=0.15, s=10, color="steelblue")
plot_min = min(scatter_sample["DepDelay"].quantile(0.01), scatter_sample["ArrDelay"].quantile(0.01))
plot_max = max(scatter_sample["DepDelay"].quantile(0.99), scatter_sample["ArrDelay"].quantile(0.99))
plt.plot([plot_min, plot_max], [plot_min, plot_max], color="red", linestyle="--", label="ArrDelay = DepDelay")
plt.xlim(plot_min, plot_max)
plt.ylim(plot_min, plot_max)
plt.title("Связь задержки отправления и прибытия")
plt.xlabel("Задержка отправления, мин")
plt.ylabel("Задержка прибытия, мин")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_04_dep_arr_scatter.png")

pearson_correlation = analysis_df[["DepDelay", "ArrDelay"]].corr(method="pearson").iloc[0, 1]
spearman_correlation = analysis_df[["DepDelay", "ArrDelay"]].corr(method="spearman").iloc[0, 1]
print("=" * 70)
print("ШАГ 12. КОРРЕЛЯЦИЯ DepDelay и ArrDelay")
print("=" * 70)
print(f"Корреляция Пирсона: {pearson_correlation:.3f}")
print(f"Корреляция Спирмена: {spearman_correlation:.3f}")

# ----------------------------------------------------------------------
# Шаг 13. Анализ компенсации задержки отправления
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 13. КОМПЕНСАЦИЯ ЗАДЕРЖКИ ОТПРАВЛЕНИЯ (DepDelay >= 15)")
print("=" * 70)
departure_delayed = analysis_df.loc[analysis_df["DepDelay"] >= 15].copy()
departure_delayed["RecoveredMinutes"] = departure_delayed["DepDelay"] - departure_delayed["ArrDelay"]

recovery_summary = pd.Series({
    "Число рейсов с DepDelay >= 15": len(departure_delayed),
    "Задержка уменьшилась, %": (departure_delayed["RecoveredMinutes"] > 0).mean() * 100,
    "Задержка не изменилась, %": (departure_delayed["RecoveredMinutes"] == 0).mean() * 100,
    "Задержка увеличилась, %": (departure_delayed["RecoveredMinutes"] < 0).mean() * 100,
    "Среднее уменьшение задержки, мин": departure_delayed["RecoveredMinutes"].mean(),
    "Медианное уменьшение задержки, мин": departure_delayed["RecoveredMinutes"].median(),
})
display(recovery_summary.round(2))

recovered_to_below_15 = (departure_delayed["ArrDelay"] < 15).mean() * 100
print(f"Доля рейсов, снизивших задержку прибытия до уровня менее 15 минут: {recovered_to_below_15:.2f}%")
recovery_summary.rename("value").to_frame().to_csv(
    REPORT_DIR / "work_04_recovery_summary.csv", encoding="utf-8-sig"
)

# ----------------------------------------------------------------------
# Шаг 14. Среднее и медиана по месяцам
# ----------------------------------------------------------------------
monthly_delay_summary = (
    analysis_df.groupby("Month")
    .agg(
        flight_count=("ArrDelay", "size"),
        mean_arrival_delay=("ArrDelay", "mean"),
        median_arrival_delay=("ArrDelay", "median"),
        p90_arrival_delay=("ArrDelay", lambda v: v.quantile(0.90)),
        delayed_15_share=("ArrDelay", lambda v: (v >= 15).mean() * 100),
    )
    .reset_index()
)
print("=" * 70)
print("ШАГ 14. ЗАДЕРЖКИ ПРИБЫТИЯ ПО МЕСЯЦАМ")
print("=" * 70)
display(monthly_delay_summary.round(2))

plt.figure(figsize=(11, 5))
plt.plot(monthly_delay_summary["Month"], monthly_delay_summary["mean_arrival_delay"], marker="o", label="Средняя задержка")
plt.plot(monthly_delay_summary["Month"], monthly_delay_summary["median_arrival_delay"], marker="s", label="Медианная задержка")
plt.xticks(range(1, 13))
plt.title("Средняя и медианная задержка прибытия по месяцам")
plt.xlabel("Месяц")
plt.ylabel("Задержка, мин")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_04_monthly_mean_median.png")

# ----------------------------------------------------------------------
# Шаг 15. Эмпирическая функция распределения
# ----------------------------------------------------------------------
arr_delay_sorted = np.sort(analysis_df["ArrDelay"].dropna().to_numpy())
cumulative_probability = np.arange(1, len(arr_delay_sorted) + 1) / len(arr_delay_sorted)

plt.figure(figsize=(11, 5))
plt.plot(arr_delay_sorted, cumulative_probability, color="darkorange")
plt.axvline(15, color="red", linestyle="--", label="15 минут")
plt.axhline(0.90, color="gray", linestyle=":", label="90% рейсов")
plt.xlim(analysis_df["ArrDelay"].quantile(0.01), analysis_df["ArrDelay"].quantile(0.99))
plt.title("Эмпирическая функция распределения задержки прибытия")
plt.xlabel("Задержка прибытия, мин")
plt.ylabel("Доля рейсов с задержкой не более указанной")
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_04_arr_delay_ecdf.png")

# ----------------------------------------------------------------------
# Шаг 16. Сохранение результатов
# ----------------------------------------------------------------------
basic_statistics.to_csv(REPORT_DIR / "work_04_basic_statistics.csv")
extended_statistics.to_csv(REPORT_DIR / "work_04_delay_statistics.csv")
threshold_table.to_csv(REPORT_DIR / "work_04_delay_thresholds.csv", index=False)
monthly_delay_summary.to_csv(REPORT_DIR / "work_04_monthly_summary.csv", index=False)
departure_status_summary.to_csv(REPORT_DIR / "work_04_departure_status.csv")
arrival_status_summary.to_csv(REPORT_DIR / "work_04_arrival_status.csv")
delay_change_summary.to_csv(REPORT_DIR / "work_04_delay_change_summary.csv")
largest_arrival_delays.to_csv(REPORT_DIR / "work_04_largest_arrival_delays.csv", index=False)
earliest_arrivals.to_csv(REPORT_DIR / "work_04_earliest_arrivals.csv", index=False)

pd.DataFrame([{
    "pearson_dep_arr": round(float(pearson_correlation), 4),
    "spearman_dep_arr": round(float(spearman_correlation), 4),
    "iqr_q1": float(q1), "iqr_q3": float(q3), "iqr": float(iqr),
    "iqr_lower_bound": float(lower_iqr_bound), "iqr_upper_bound": float(upper_iqr_bound),
    "iqr_outlier_count": iqr_outlier_count,
    "iqr_outlier_share_percent": round(iqr_outlier_share, 2),
    "recovered_below_15_percent": round(float(recovered_to_below_15), 2),
}]).to_csv(REPORT_DIR / "work_04_summary.csv", index=False, encoding="utf-8-sig")

analysis_df.to_parquet(PROCESSED_DIR / "flights_2008_delay_analysis.parquet", index=False)
print("=" * 70)
print("ШАГ 16. СОХРАНЕНО")
print("=" * 70)
print("Сохранено: flights_2008_delay_analysis.parquet —", analysis_df.shape)
print("Сохранено: work_04_*.csv и figures/work_04_*.png")

# ======================================================================
# ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ — Вариант 9 «Анализ ранних прибытий»
# ======================================================================
print("=" * 70)
print("ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ (Вариант 9) — АНАЛИЗ РАННИХ ПРИБЫТИЙ")
print("=" * 70)

early_mask = analysis_df["ArrDelay"] < 0
early = analysis_df.loc[early_mask]
print("Число рейсов с ранним прибытием (ArrDelay < 0):", len(early))
print(f"Доля ранних прибытий: {early_mask.mean() * 100:.2f}%")
print(f"Медианное раннее прибытие: {early['ArrDelay'].median():.1f} мин "
      f"(на {-early['ArrDelay'].median():.1f} мин раньше расписания)")
print(f"Среднее раннее прибытие: {early['ArrDelay'].mean():.2f} мин")

early_summary = pd.DataFrame([{
    "n_early": len(early),
    "share_percent": round(float(early_mask.mean() * 100), 2),
    "median_arr_delay": float(early["ArrDelay"].median()),
    "median_minutes_early": float(-early["ArrDelay"].median()),
    "mean_arr_delay": round(float(early["ArrDelay"].mean()), 2),
}])
early_summary.to_csv(REPORT_DIR / "work_04_variant9_early_summary.csv", index=False, encoding="utf-8-sig")

# --- Распределение по маршрутам ---
route_early = (
    analysis_df.groupby("Route", observed=True)
    .agg(n_flights=("ArrDelay", "size"),
         n_early=("ArrDelay", lambda s: (s < 0).sum()),
         early_share_percent=("ArrDelay", lambda s: (s < 0).mean() * 100),
         median_arr_delay=("ArrDelay", "median"))
    .reset_index()
)
MIN_ROUTE_N = 50  # учебный порог: в выборке максимум 137 рейсов на маршрут
route_early = route_early.loc[route_early["n_flights"] >= MIN_ROUTE_N].sort_values("early_share_percent", ascending=False)
print(f"\nТоп-15 маршрутов (n >= {MIN_ROUTE_N}) по доле ранних прибытий:")
display(route_early.head(15).round(2))
print("\nТоп-15 маршрутов по числу ранних прибытий:")
display(route_early.sort_values("n_early", ascending=False).head(15).round(2))
route_early.to_csv(REPORT_DIR / "work_04_variant9_routes.csv", index=False)

# --- Зависимость от расстояния ---
distance_bins = [0, 300, 600, 1000, 1500, np.inf]
distance_labels = ["<300 миль", "300–599", "600–999", "1000–1499", "≥1500"]
analysis_df["DistanceGroup"] = pd.cut(analysis_df["Distance"], bins=distance_bins, labels=distance_labels, right=False)
early_by_distance = (
    analysis_df.groupby("DistanceGroup", observed=True)
    .agg(n_flights=("ArrDelay", "size"),
         n_early=("ArrDelay", lambda s: (s < 0).sum()),
         early_share_percent=("ArrDelay", lambda s: (s < 0).mean() * 100),
         median_arr_delay=("ArrDelay", "median"))
    .reset_index()
)
print("\nРанние прибытия по группам расстояния:")
display(early_by_distance.round(2))
early_by_distance.to_csv(REPORT_DIR / "work_04_variant9_by_distance.csv", index=False)

# --- Зависимость от плановой продолжительности ---
duration_bins = [0, 60, 120, 180, 240, np.inf]
duration_labels = ["<60 мин", "60–119", "120–179", "180–239", "≥240"]
analysis_df["DurationGroup"] = pd.cut(analysis_df["CRSElapsedTime"], bins=duration_bins, labels=duration_labels, right=False)
early_by_duration = (
    analysis_df.groupby("DurationGroup", observed=True)
    .agg(n_flights=("ArrDelay", "size"),
         n_early=("ArrDelay", lambda s: (s < 0).sum()),
         early_share_percent=("ArrDelay", lambda s: (s < 0).mean() * 100),
         median_arr_delay=("ArrDelay", "median"))
    .reset_index()
)
print("\nРанние прибытия по группам плановой продолжительности:")
display(early_by_duration.round(2))
early_by_duration.to_csv(REPORT_DIR / "work_04_variant9_by_duration.csv", index=False)

# --- Связь с ранним/поздним отправлением ---
analysis_df["DepDelayGroup"] = pd.cut(
    analysis_df["DepDelay"],
    bins=[-np.inf, -0.001, 14.999, 59.999, np.inf],
    labels=["раньше расписания (<0)", "0–14 мин", "15–59 мин", "≥60 мин"],
)
early_by_departure = (
    analysis_df.groupby("DepDelayGroup", observed=True)
    .agg(n_flights=("ArrDelay", "size"),
         n_early_arrival=("ArrDelay", lambda s: (s < 0).sum()),
         early_arrival_share_percent=("ArrDelay", lambda s: (s < 0).mean() * 100),
         median_arr_delay=("ArrDelay", "median"))
    .reset_index()
)
print("\nДоля ранних прибытий в зависимости от задержки отправления:")
display(early_by_departure.round(2))
early_by_departure.to_csv(REPORT_DIR / "work_04_variant9_by_departure.csv", index=False)

# --- Особо: отправились с задержкой, а прибыли раньше расписания ---
delayed_and_early = analysis_df.loc[(analysis_df["DepDelay"] >= 15) & (analysis_df["ArrDelay"] < 0)]
print("\nРейсы, отправившиеся с задержкой ≥15 мин, но прибывшие раньше расписания:")
print("Число:", len(delayed_and_early))
print(f"Доля среди рейсов с DepDelay >= 15: {len(delayed_and_early) / len(departure_delayed) * 100:.2f}%")
print(f"Доля среди всех ранних прибытий: {len(delayed_and_early) / len(early) * 100:.2f}%")
if len(delayed_and_early):
    print(f"Медианная задержка отправления: {delayed_and_early['DepDelay'].median():.0f} мин; "
          f"медианное прибытие: {delayed_and_early['ArrDelay'].median():.0f} мин")
    display(delayed_and_early.sort_values("DepDelay", ascending=False)[
        ["FlightDate", "UniqueCarrier", "FlightNum", "Origin", "Dest",
         "CRSDepTime", "DepDelay", "ArrDelay", "Distance", "ActualElapsedTime", "CRSElapsedTime"]
    ].head(15))
delayed_and_early.to_csv(REPORT_DIR / "work_04_variant9_delayed_dep_early_arr.csv", index=False)

# --- График: доля ранних прибытий по категориям задержки отправления ---
plt.figure(figsize=(10, 5))
plt.bar(early_by_departure["DepDelayGroup"].astype(str), early_by_departure["early_arrival_share_percent"], color="seagreen")
plt.title("Доля ранних прибытий по категориям задержки отправления")
plt.xlabel("Категория задержки отправления")
plt.ylabel("Доля ранних прибытий, %")
plt.grid(axis="y", alpha=0.3)
save_figure("work_04_variant9_early_by_departure.png")

plt.figure(figsize=(10, 5))
plt.bar(early_by_distance["DistanceGroup"].astype(str), early_by_distance["early_share_percent"], color="steelblue")
plt.title("Доля ранних прибытий по группам расстояния")
plt.xlabel("Расстояние, мили")
plt.ylabel("Доля ранних прибытий, %")
plt.grid(axis="y", alpha=0.3)
save_figure("work_04_variant9_early_by_distance.png")

print("\n[сохранено] work_04_variant9_*.csv и figures/work_04_variant9_*.png")
