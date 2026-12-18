# -*- coding: utf-8 -*-
"""
Работа № 5. Сравнительный анализ пунктуальности по времени, аэропортам,
маршрутам и перевозчикам.
Вариант 3 — Перевозчики на одном маршруте (9-й по кругу из 6 = вариант 3).

Запуск:  python work_05.py
Вход:    ../data/processed/flights_2008_quality_checked.parquet (все рейсы)
         ../data/processed/flights_2008_delay_analysis.parquet (аналитическая выборка)
Выход:   ../reports/work_05_*.csv
         ../figures/work_05_*.png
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
for _d in (REPORT_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MIN_GROUP_SIZE = 1000  # минимальный размер группы для ранжирования (учебный порог)


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------
# Шаг 1-2. Загрузка файлов и проверка структуры
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 2. Загрузка файлов и проверка структуры")
print("=" * 70)

all_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_quality_checked.parquet")
analysis_df = pd.read_parquet(PROCESSED_DIR / "flights_2008_delay_analysis.parquet")

required_analysis = {
    "FlightDate", "Month", "DayOfWeek", "ScheduledDepartureHour",
    "UniqueCarrier", "Origin", "Dest", "DepDelay", "ArrDelay",
    "Cancelled", "Diverted",
}
required_all = {"Cancelled", "Diverted", "UniqueCarrier"}

for name, frame, required in [("all_df", all_df, required_all),
                              ("analysis_df", analysis_df, required_analysis)]:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: отсутствуют поля {sorted(missing)}")

if analysis_df.empty:
    raise ValueError("Аналитическая выборка пуста.")

analysis_df["FlightDate"] = pd.to_datetime(analysis_df["FlightDate"], errors="coerce")
for column in ["DepDelay", "ArrDelay"]:
    analysis_df[column] = pd.to_numeric(analysis_df[column], errors="coerce")

valid_analysis = (
    analysis_df["Cancelled"].eq(0)
    & analysis_df["Diverted"].eq(0)
    & np.isfinite(analysis_df["DepDelay"])
    & np.isfinite(analysis_df["ArrDelay"])
)
if not valid_analysis.all():
    raise ValueError(
        "Аналитический файл содержит недопустимые статусы или отсутствующие/нечисловые задержки. "
        "Вернитесь к формированию выборки."
    )

analysis_df["Route"] = (
    analysis_df["Origin"].astype("string") + "-" + analysis_df["Dest"].astype("string")
)
analysis_df["ArrivalDelayed15"] = analysis_df["ArrDelay"] >= 15
analysis_df["ArrivalDelayed60"] = analysis_df["ArrDelay"] >= 60

print("Записей в файле контроля качества:", len(all_df))
print("Рейсов в аналитической выборке:", len(analysis_df))
print("Период аналитической выборки:", analysis_df["FlightDate"].min(), "—", analysis_df["FlightDate"].max())
print("Разность (исключённые строки):", len(all_df) - len(analysis_df),
      f"({(len(all_df) - len(analysis_df)) / len(all_df) * 100:.2f}%)")

all_df_dates = pd.to_datetime(all_df["FlightDate"], errors="coerce")
sample_summary = pd.DataFrame([
    {"dataset": "all_df (все запланированные рейсы, файл контроля качества)",
     "rows": len(all_df), "date_min": all_df_dates.min(), "date_max": all_df_dates.max()},
    {"dataset": "analysis_df (выполненные неперенаправленные рейсы с известной задержкой)",
     "rows": len(analysis_df), "date_min": analysis_df["FlightDate"].min(), "date_max": analysis_df["FlightDate"].max()},
])
sample_summary.to_csv(REPORT_DIR / "work_05_sample_summary.csv", index=False, encoding="utf-8-sig")

# ----------------------------------------------------------------------
# Шаг 3. Универсальная функция групповых показателей
# ----------------------------------------------------------------------
def summarize_delays(frame, group_columns):
    if isinstance(group_columns, str):
        group_columns = [group_columns]

    summary = (
        frame.groupby(group_columns, dropna=False, observed=True)
        .agg(
            n_flights=("ArrDelay", "size"),
            mean_dep_delay=("DepDelay", "mean"),
            mean_arr_delay=("ArrDelay", "mean"),
            median_arr_delay=("ArrDelay", "median"),
            p90_arr_delay=("ArrDelay", lambda x: x.quantile(0.90)),
            p95_arr_delay=("ArrDelay", lambda x: x.quantile(0.95)),
            delayed15_count=("ArrivalDelayed15", "sum"),
            delayed15_share=("ArrivalDelayed15", "mean"),
            delayed60_share=("ArrivalDelayed60", "mean"),
        )
        .reset_index()
    )

    summary["delayed15_percent"] = summary["delayed15_share"] * 100
    summary["delayed60_percent"] = summary["delayed60_share"] * 100
    summary["eligible_for_ranking"] = summary["n_flights"] >= MIN_GROUP_SIZE
    return summary


carrier_summary = summarize_delays(analysis_df, "UniqueCarrier")
print("=" * 70)
print("ШАГ 3. ПОКАЗАТЕЛИ ПЕРЕВОЗЧИКОВ")
print("=" * 70)
display(carrier_summary.sort_values("n_flights", ascending=False).round(2))
print("Сумма n_flights по группам:", int(carrier_summary["n_flights"].sum()), "| len(analysis_df):", len(analysis_df))

# ----------------------------------------------------------------------
# Шаг 4. Анализ по месяцам и дням недели
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 4. ПО МЕСЯЦАМ И ДНЯМ НЕДЕЛИ")
print("=" * 70)
monthly_summary = summarize_delays(analysis_df, "Month").sort_values("Month")
weekday_summary = summarize_delays(analysis_df, "DayOfWeek").sort_values("DayOfWeek")
display(monthly_summary.round(2))
display(weekday_summary.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(monthly_summary["Month"], monthly_summary["mean_arr_delay"], marker="o", label="Среднее")
axes[0].plot(monthly_summary["Month"], monthly_summary["median_arr_delay"], marker="s", label="Медиана")
axes[0].plot(monthly_summary["Month"], monthly_summary["p90_arr_delay"], marker="^", label="90-й процентиль")
axes[0].set_title("Задержка прибытия по месяцам")
axes[0].set_xlabel("Месяц")
axes[0].set_ylabel("Задержка, мин")
axes[0].set_xticks(range(1, 13))
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].bar(weekday_summary["DayOfWeek"], weekday_summary["delayed15_percent"], color="steelblue")
axes[1].set_title("Доля задержек ≥ 15 минут по дням недели")
axes[1].set_xlabel("День недели: 1 — понедельник, 7 — воскресенье")
axes[1].set_ylabel("Доля рейсов, %")
axes[1].set_xticks(range(1, 8))
axes[1].grid(axis="y", alpha=0.3)
save_figure("work_05_calendar_comparison.png")

# ----------------------------------------------------------------------
# Шаг 5. Анализ по плановому часу отправления
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 5. ПО ПЛАНОВОМУ ЧАСУ ОТПРАВЛЕНИЯ")
print("=" * 70)
valid_hour_mask = (
    analysis_df["ScheduledDepartureHour"].notna()
    & analysis_df["ScheduledDepartureHour"].between(0, 23)
)
hour_df = analysis_df.loc[valid_hour_mask].copy()
hourly_summary = summarize_delays(hour_df, "ScheduledDepartureHour").sort_values("ScheduledDepartureHour")
display(hourly_summary.round(2))

fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
axes[0].bar(hourly_summary["ScheduledDepartureHour"].astype(int), hourly_summary["n_flights"], color="gray")
axes[0].set_title("Число рейсов по плановому часу отправления")
axes[0].set_ylabel("Число рейсов")
axes[1].plot(hourly_summary["ScheduledDepartureHour"].astype(int), hourly_summary["delayed15_percent"],
             marker="o", color="darkorange")
axes[1].set_title("Доля задержек прибытия ≥ 15 минут")
axes[1].set_xlabel("Плановый час отправления, местное время")
axes[1].set_ylabel("Доля рейсов, %")
axes[1].set_xticks(range(24))
for ax in axes:
    ax.grid(alpha=0.3)
save_figure("work_05_hourly_comparison.png")
print("Строк без корректного планового часа:", int((~valid_hour_mask).sum()))

# ----------------------------------------------------------------------
# Шаг 6. Сравнение аэропортов отправления и назначения
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 6. АЭРОПОРТЫ ОТПРАВЛЕНИЯ И НАЗНАЧЕНИЯ")
print("=" * 70)
origin_summary = summarize_delays(analysis_df, "Origin")
destination_summary = summarize_delays(analysis_df, "Dest")

origin_ranked = origin_summary.loc[
    origin_summary["eligible_for_ranking"] & origin_summary["Origin"].notna()
].copy()
destination_ranked = destination_summary.loc[
    destination_summary["eligible_for_ranking"] & destination_summary["Dest"].notna()
].copy()

print("Аэропортов отправления всего:", len(origin_summary), "| прошли порог:", len(origin_ranked))
print("Аэропортов назначения всего:", len(destination_summary), "| прошли порог:", len(destination_ranked))
print("\nТоп-20 аэропортов отправления по средней задержке отправления:")
display(origin_ranked.sort_values("mean_dep_delay", ascending=False).head(20).round(2))
print("\nТоп-20 аэропортов назначения по доле задержек прибытия ≥ 15 мин:")
display(destination_ranked.sort_values("delayed15_percent", ascending=False).head(20).round(2))

top_destinations = destination_ranked.nlargest(15, "n_flights").sort_values("delayed15_percent")
plt.figure(figsize=(11, 7))
plt.barh(top_destinations["Dest"].astype(str), top_destinations["delayed15_percent"], color="darkorange")
plt.title("Доля задержек прибытия ≥ 15 минут: 15 крупнейших аэропортов назначения")
plt.xlabel("Доля рейсов аналитической выборки, %")
plt.ylabel("Аэропорт назначения")
plt.grid(axis="x", alpha=0.3)
save_figure("work_05_destination_comparison.png")

# ----------------------------------------------------------------------
# Шаг 7. Сравнение маршрутов
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 7. МАРШРУТЫ")
print("=" * 70)
route_summary = summarize_delays(analysis_df, "Route")
route_ranked = route_summary.loc[
    route_summary["eligible_for_ranking"] & route_summary["Route"].notna()
].copy()

route_carrier_counts = (
    analysis_df.groupby("Route", observed=True)["UniqueCarrier"]
    .nunique().rename("n_carriers").reset_index()
)
route_summary = route_summary.merge(route_carrier_counts, on="Route", how="left", validate="one_to_one")

print("Маршрутов всего:", len(route_summary), "| прошли порог:", len(route_ranked))
if len(route_ranked):
    display(route_ranked.sort_values("delayed15_percent", ascending=False).head(20).round(2))
else:
    print("Ни один маршрут не достиг порога MIN_GROUP_SIZE =", MIN_GROUP_SIZE,
          "; для маршрутов порог нужно снизить и обосновать в отчёте.")
print("\nТоп-20 маршрутов по числу рейсов (с числом перевозчиков):")
display(route_summary.sort_values("n_flights", ascending=False).head(20).round(2))

# ----------------------------------------------------------------------
# Шаг 8. Сравнение ранжирований перевозчиков
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 8. РАНЖИРОВАНИЕ ПЕРЕВОЗЧИКОВ")
print("=" * 70)
carrier_ranked = carrier_summary.loc[
    carrier_summary["eligible_for_ranking"] & carrier_summary["UniqueCarrier"].notna()
].copy()

ranking_columns = ["mean_arr_delay", "median_arr_delay", "p90_arr_delay", "delayed15_percent"]
for column in ranking_columns:
    carrier_ranked["rank_" + column] = carrier_ranked[column].rank(method="min", ascending=True)

display(
    carrier_ranked[["UniqueCarrier", "n_flights"] + ranking_columns
                   + ["rank_" + c for c in ranking_columns]]
    .sort_values("rank_delayed15_percent").round(2)
)

# ----------------------------------------------------------------------
# Шаг 9. Анализ отмен и перенаправлений (на all_df!)
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 9. ОТМЕНЫ И ПЕРЕНАПРАВЛЕНИЯ (все запланированные рейсы)")
print("=" * 70)
valid_status = (
    all_df["Cancelled"].isin([0, 1]) & all_df["Diverted"].isin([0, 1])
    & ~(all_df["Cancelled"].eq(1) & all_df["Diverted"].eq(1))
)
status_df = all_df.loc[valid_status].copy()
status_df["CompletedNormally"] = status_df["Cancelled"].eq(0) & status_df["Diverted"].eq(0)

status_summary = (
    status_df.groupby("UniqueCarrier", dropna=False, observed=True)
    .agg(
        n_status_known=("Cancelled", "size"),
        cancelled_count=("Cancelled", "sum"),
        diverted_count=("Diverted", "sum"),
        completed_count=("CompletedNormally", "sum"),
    )
    .reset_index()
)
status_summary["cancelled_percent"] = 100 * status_summary["cancelled_count"] / status_summary["n_status_known"]
status_summary["diverted_percent"] = 100 * status_summary["diverted_count"] / status_summary["n_status_known"]

excluded_status_counts = (
    all_df.loc[~valid_status]
    .groupby("UniqueCarrier", dropna=False, observed=True)
    .size().rename("excluded_status_rows").reset_index()
)
status_summary = status_summary.merge(excluded_status_counts, on="UniqueCarrier",
                                      how="outer", validate="one_to_one")
status_summary["excluded_status_rows"] = status_summary["excluded_status_rows"].fillna(0).astype(int)

display(status_summary.sort_values("n_status_known", ascending=False).round(2))
print("Строк с некорректным или противоречивым статусом:", int((~valid_status).sum()))
print("Проверка: сумма n_status_known + excluded =", int(status_summary["n_status_known"].sum() + status_summary["excluded_status_rows"].sum()),
      "| len(all_df) =", len(all_df))
print("Проверка: completed+cancelled+diverted =", int(status_summary[["completed_count", "cancelled_count", "diverted_count"]].sum().sum()),
      "| n_status_known =", int(status_summary["n_status_known"].sum()))

# ----------------------------------------------------------------------
# Шаг 10. Объединённая таблица показателей перевозчиков
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 10. DASHBOARD ПЕРЕВОЗЧИКОВ (РАЗНЫЕ ЗНАМЕНАТЕЛИ)")
print("=" * 70)
carrier_dashboard = carrier_summary.merge(status_summary, on="UniqueCarrier", how="outer", validate="one_to_one")
display(carrier_dashboard.sort_values("n_status_known", ascending=False).round(2))

# ----------------------------------------------------------------------
# Шаг 11. Стандартизация: два перевозчика на общей структуре «маршрут–месяц»
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 11. СТАНДАРТИЗАЦИЯ ДВУХ ПЕРЕВОЗЧИКОВ")
print("=" * 70)
MIN_CELL_SIZE = 100
selected_carriers = (
    analysis_df["UniqueCarrier"].dropna().value_counts().head(2).index.tolist()
)
standardized_comparison = pd.DataFrame()
standardization_cells = pd.DataFrame()
max_cell_n = 0

if len(selected_carriers) < 2:
    print("Для сравнения необходимы хотя бы два перевозчика.")
else:
    print("Сравниваемая пара:", selected_carriers)
    pair_df = analysis_df.loc[
        analysis_df["UniqueCarrier"].isin(selected_carriers)
        & analysis_df["Route"].notna()
        & analysis_df["Month"].between(1, 12)
    ].copy()

    cell_summary = (
        pair_df.groupby(["Route", "Month", "UniqueCarrier"], observed=True)
        .agg(n=("ArrDelay", "size"), p=("ArrivalDelayed15", "mean"))
        .reset_index()
    )
    n_wide = cell_summary.pivot(index=["Route", "Month"], columns="UniqueCarrier", values="n").reindex(columns=selected_carriers)
    p_wide = cell_summary.pivot(index=["Route", "Month"], columns="UniqueCarrier", values="p").reindex(columns=selected_carriers)
    max_cell_n = int(n_wide.max().max()) if not n_wide.empty else 0
    common_mask = n_wide.ge(MIN_CELL_SIZE).all(axis=1)
    n_common = n_wide.loc[common_mask].copy()
    p_common = p_wide.loc[common_mask].copy()

    if n_common.empty:
        print("Нет общих ячеек достаточного размера (MIN_CELL_SIZE =", MIN_CELL_SIZE,
              "). Стандартизованное сравнение не выполняется.")
        print("Максимальное число рейсов одной ячейки 'маршрут-месяц':",
              int(n_wide.max().max()) if not n_wide.empty else 0)
    else:
        pooled_counts = n_common.sum(axis=1)
        weights = pooled_counts / pooled_counts.sum()
        standardization_cells = (
            n_common.add_prefix("n_").join(p_common.add_prefix("p_"))
            .assign(weight=weights).reset_index()
        )
        comparison_rows = []
        for carrier in selected_carriers:
            carrier_rows = analysis_df.loc[analysis_df["UniqueCarrier"].eq(carrier)]
            common_n = int(n_common[carrier].sum())
            common_delayed = (n_common[carrier] * p_common[carrier]).sum()
            comparison_rows.append({
                "UniqueCarrier": carrier,
                "n_all_analysis": len(carrier_rows),
                "raw_all_percent": carrier_rows["ArrivalDelayed15"].mean() * 100,
                "n_common_cells": common_n,
                "common_coverage_percent": 100 * common_n / len(carrier_rows),
                "raw_common_percent": 100 * common_delayed / common_n,
                "standardized_percent": 100 * (weights * p_common[carrier]).sum(),
            })
        standardized_comparison = pd.DataFrame(comparison_rows)
        display(standardized_comparison.round(2))
        print("Число общих ячеек:", len(n_common))

std_status = pd.DataFrame([{
    "standardization_performed": bool(not standardized_comparison.empty),
    "selected_carriers": ", ".join(map(str, selected_carriers)),
    "min_cell_size": MIN_CELL_SIZE,
    "max_cell_n": max_cell_n,
    "reason": ("" if not standardized_comparison.empty else
               "Нет общих ячеек «маршрут–месяц» с числом рейсов >= MIN_CELL_SIZE у каждого "
               "перевозчика; стандартизованное сравнение не выполняется. "
               "Максимальное число рейсов одной ячейки — " + str(max_cell_n)),
}])
std_status.to_csv(REPORT_DIR / "work_05_standardization_status.csv", index=False, encoding="utf-8-sig")

# ----------------------------------------------------------------------
# Шаг 12. Устойчивость к порогу размера группы
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 12. ЧУВСТВИТЕЛЬНОСТЬ К ПОРОГУ РАЗМЕРА ГРУППЫ")
print("=" * 70)
sensitivity_rows = []
for min_size in [100, 500, 1000, 5000]:
    eligible = origin_summary.loc[
        origin_summary["Origin"].notna() & (origin_summary["n_flights"] >= min_size)
    ]
    top_airports = eligible.nlargest(5, "delayed15_percent")["Origin"].astype(str).tolist()
    sensitivity_rows.append({
        "minimum_group_size": min_size,
        "n_eligible_airports": len(eligible),
        "top5_by_delayed15": ", ".join(top_airports),
    })
sensitivity_table = pd.DataFrame(sensitivity_rows)
display(sensitivity_table)

# ----------------------------------------------------------------------
# Шаг 13. Сохранение результатов
# ----------------------------------------------------------------------
tables_to_save = {
    "monthly_summary": monthly_summary,
    "weekday_summary": weekday_summary,
    "hourly_summary": hourly_summary,
    "origin_summary": origin_summary,
    "destination_summary": destination_summary,
    "route_summary": route_summary,
    "carrier_summary": carrier_ranked,
    "status_summary": status_summary,
    "carrier_dashboard": carrier_dashboard,
    "group_size_sensitivity": sensitivity_table,
}
for name, table in tables_to_save.items():
    table.to_csv(REPORT_DIR / f"work_05_{name}.csv", index=False)

if not standardized_comparison.empty:
    standardized_comparison.to_csv(REPORT_DIR / "work_05_standardized_comparison.csv", index=False)
    standardization_cells.to_csv(REPORT_DIR / "work_05_standardization_cells.csv", index=False)
carrier_summary.to_csv(REPORT_DIR / "work_05_carrier_summary_all_groups.csv", index=False)
print("[сохранено] work_05_*.csv и figures/work_05_*.png")

# ======================================================================
# ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ — Вариант 3 «Перевозчики на одном маршруте»
# ======================================================================
print("=" * 70)
print("ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ (Вариант 3) — ПЕРЕВОЗЧИКИ НА ОДНОМ МАРШРУТЕ")
print("=" * 70)

MIN_CARRIER_ROUTE_N = 50   # минимальное число рейсов перевозчика на маршруте
TARGET_ROUTE = "LGA-ORD"    # выбран: обслуживается двумя крупными перевозчиками AA и UA

route_carrier_all = (
    analysis_df.groupby(["Route", "UniqueCarrier"], observed=True)
    .agg(n_flights=("ArrDelay", "size"),
         mean_arr_delay=("ArrDelay", "mean"),
         median_arr_delay=("ArrDelay", "median"),
         delayed15_percent=("ArrivalDelayed15", lambda s: s.mean() * 100))
    .reset_index()
)
qualifying = route_carrier_all.loc[route_carrier_all["n_flights"] >= MIN_CARRIER_ROUTE_N]
route_multi = (
    qualifying.groupby("Route", observed=True)
    .filter(lambda g: g["UniqueCarrier"].nunique() >= 2)
    .groupby("Route", observed=True)["n_flights"].sum()
    .sort_values(ascending=False)
)
print(f"Маршруты с ≥2 перевозчиками (у каждого ≥{MIN_CARRIER_ROUTE_N} рейсов):")
display(route_multi.to_frame("total_flights"))

route_df = analysis_df.loc[analysis_df["Route"].eq(TARGET_ROUTE)].copy()
print(f"\nВыбран маршрут: {TARGET_ROUTE}, всего рейсов в аналитической выборке: {len(route_df)}")

# 1. Показатели на всём доступном периоде
variant3_all = summarize_delays(route_df, "UniqueCarrier")
variant3_all = variant3_all.sort_values("n_flights", ascending=False)
variant3_all["route"] = TARGET_ROUTE
print("\n1. Показатели перевозчиков на маршруте за весь период:")
display(variant3_all.round(2))
variant3_all.to_csv(REPORT_DIR / "work_05_variant3_all_period.csv", index=False)

# 2. Месячная структура рейсов
monthly_counts = pd.crosstab(route_df["Month"], route_df["UniqueCarrier"])
print("\n2. Месячная структура: число рейсов по месяцам и перевозчикам:")
display(monthly_counts)
monthly_counts.to_csv(REPORT_DIR / "work_05_variant3_monthly_counts.csv")

monthly_share = (monthly_counts.div(monthly_counts.sum(axis=1), axis=0) * 100).round(1)
print("\nДоля перевозчика внутри месяца, %:")
display(monthly_share)

monthly_by_carrier = summarize_delays(route_df, ["Month", "UniqueCarrier"]).sort_values(["Month", "UniqueCarrier"])
print("\nПоказатели по месяцам на маршруте:")
display(monthly_by_carrier.round(2))
monthly_by_carrier.to_csv(REPORT_DIR / "work_05_variant3_monthly_metrics.csv", index=False)

# 3. Сравнение на общих месяцах
MIN_MONTH_N = 3
carriers_on_route = sorted(route_df["UniqueCarrier"].dropna().unique().tolist())
common_months = None
for carrier in carriers_on_route:
    months_c = set(monthly_counts.index[monthly_counts[carrier] >= MIN_MONTH_N])
    common_months = months_c if common_months is None else (common_months & months_c)
common_months = sorted(common_months)
print(f"\n3. Общие месяцы (у обоих перевозчиков ≥{MIN_MONTH_N} рейсов в месяце): {common_months}")
if common_months:
    common_df = route_df.loc[route_df["Month"].isin(common_months)]
    variant3_common = summarize_delays(common_df, "UniqueCarrier").sort_values("n_flights", ascending=False)
    variant3_common["months_used"] = len(common_months)
    display(variant3_common.round(2))
    variant3_common.to_csv(REPORT_DIR / "work_05_variant3_common_months.csv", index=False)
    display(variant3_common.round(2))
else:
    print("Общих месяцев с достаточным числом рейсов нет.")

# 4. Построения графиков варианта 3
plt.figure(figsize=(11, 5))
bottom = np.zeros(len(monthly_counts))
colors = ["steelblue", "darkorange", "seagreen", "mediumpurple"]
for i, carrier in enumerate(monthly_counts.columns):
    plt.bar(monthly_counts.index, monthly_counts[carrier], bottom=bottom,
            label=str(carrier), color=colors[i % len(colors)])
    bottom += monthly_counts[carrier].to_numpy()
plt.title(f"Число рейсов маршрута {TARGET_ROUTE} по месяцам и перевозчикам")
plt.xlabel("Месяц")
plt.ylabel("Число рейсов")
plt.xticks(range(1, 13))
plt.legend(title="Перевозчик")
plt.grid(axis="y", alpha=0.3)
save_figure("work_05_variant3_monthly_counts.png")

plt.figure(figsize=(10, 5))
metric = variant3_all.set_index("UniqueCarrier")["delayed15_percent"]
plt.bar(metric.index.astype(str), metric.values, color="steelblue")
plt.title(f"Доля задержек прибытия ≥15 мин на маршруте {TARGET_ROUTE} (весь период)")
plt.xlabel("Перевозчик")
plt.ylabel("Доля рейсов, %")
plt.grid(axis="y", alpha=0.3)
save_figure("work_05_variant3_delayed15.png")

variant3_note = pd.DataFrame([{
    "route": TARGET_ROUTE,
    "min_carrier_route_n": MIN_CARRIER_ROUTE_N,
    "min_month_n": MIN_MONTH_N,
    "total_flights": len(route_df),
    "common_months": ", ".join(map(str, common_months)) if common_months else "",
    "limitations": ("Малые объёмы (десятки рейсов на перевозчика) — оценки нестабильны; "
                    "сравнение не учитывает погоду, загруженность аэропортов, время суток, "
                    "тип ВС, сезонность и структуру расписания; не является причинным выводом."),
}])
variant3_note.to_csv(REPORT_DIR / "work_05_variant3_note.csv", index=False, encoding="utf-8-sig")

print("\n[сохранено] work_05_variant3_*.csv и figures/work_05_variant3_*.png")
