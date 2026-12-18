# -*- coding: utf-8 -*-
"""
Работа № 2. Преобразование календарных данных и времени.
Вариант 1 — Внутрисуточная структура рейсов (9-й по кругу из 4 = вариант 1).

Запуск:  python work_02.py
Вход:    ../data/flights_2008.csv
Выход:   ../data/processed/flights_2008_time_processed.parquet (и .csv)
         ../reports/work_02_*.csv
         ../figures/work_02_*.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 150)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.unicode_minus"] = False


def display(obj):
    """Замена IPython display() для обычного скрипта."""
    if hasattr(obj, "to_string"):
        print(obj.to_string())
    else:
        print(obj)


NOTEBOOK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = NOTEBOOK_DIR.parent
DATA_PATH = PROJECT_DIR / "data" / "flights_2008.csv"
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
# Шаг 1. Загрузка исходного файла
# ----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH, low_memory=False)
print("=" * 70)
print("ШАГ 1. Загрузка")
print("=" * 70)
print("Размер таблицы:", df.shape)

# ----------------------------------------------------------------------
# Шаг 2. Формирование календарной даты
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 2. Календарная дата")
print("=" * 70)
df["FlightDate"] = pd.to_datetime(
    {
        "year": pd.to_numeric(df["Year"], errors="coerce"),
        "month": pd.to_numeric(df["Month"], errors="coerce"),
        "day": pd.to_numeric(df["DayofMonth"], errors="coerce"),
    },
    errors="coerce",
)
display(df[["Year", "Month", "DayofMonth", "FlightDate"]].head())

invalid_date_count = int(df["FlightDate"].isna().sum())
print("Число некорректных дат:", invalid_date_count)
if invalid_date_count:
    display(df.loc[df["FlightDate"].isna(), ["Year", "Month", "DayofMonth"]].head(20))
print("Период наблюдений:", df["FlightDate"].min(), "—", df["FlightDate"].max())

# ----------------------------------------------------------------------
# Шаг 3. Проверка дня недели
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 3. Проверка дня недели")
print("=" * 70)
df["CalculatedDayOfWeek"] = df["FlightDate"].dt.day_of_week + 1
df["DayOfWeekMismatch"] = df["CalculatedDayOfWeek"] != df["DayOfWeek"]
mismatch_count = int(df["DayOfWeekMismatch"].sum())
print("Число несоответствий дня недели:", mismatch_count)
if mismatch_count:
    display(
        df.loc[
            df["DayOfWeekMismatch"],
            ["Year", "Month", "DayofMonth", "DayOfWeek",
             "CalculatedDayOfWeek", "FlightDate"],
        ].head(20)
    )

# ----------------------------------------------------------------------
# Шаг 4. Разработка функции проверки HHMM
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 4. Валидация формата HHMM")
print("=" * 70)


def validate_hhmm(series):
    values = pd.to_numeric(series, errors="coerce")

    is_integer = values.isna() | np.isclose(values, np.round(values))

    integer_values = values.round()
    hours = integer_values // 100
    minutes = integer_values % 100

    standard_time = hours.between(0, 23) & minutes.between(0, 59)
    midnight_2400 = (hours == 24) & (minutes == 0)

    valid = values.isna() | (is_integer & (standard_time | midnight_2400))
    return valid


time_columns = ["CRSDepTime", "CRSArrTime", "DepTime", "ArrTime"]

time_validation_results = []
for column in time_columns:
    valid_mask = validate_hhmm(df[column])
    time_validation_results.append({
        "column": column,
        "missing": int(df[column].isna().sum()),
        "invalid": int((~valid_mask).sum()),
        "value_2400": int((df[column] == 2400).sum()),
    })

time_validation_table = pd.DataFrame(time_validation_results)
display(time_validation_table)

# ----------------------------------------------------------------------
# Шаг 5. Просмотр недопустимых значений
# ----------------------------------------------------------------------
for column in time_columns:
    valid_mask = validate_hhmm(df[column])
    invalid_values = df.loc[~valid_mask, column].value_counts(dropna=False).head(20)
    print(f"\nНедопустимые значения в {column}:")
    display(invalid_values if len(invalid_values) else pd.Series(dtype=int, name="нет недопустимых значений"))

# ----------------------------------------------------------------------
# Шаг 6. Преобразование HHMM в минуты от начала суток
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 6. HHMM → минуты от начала суток")
print("=" * 70)


def hhmm_to_minutes(series):
    values = pd.to_numeric(series, errors="coerce")
    integer_values = values.round()
    hours = integer_values // 100
    minutes = integer_values % 100

    valid_standard = hours.between(0, 23) & minutes.between(0, 59)
    valid_2400 = (hours == 24) & (minutes == 0)

    result = pd.Series(np.nan, index=series.index, dtype="float64")
    result.loc[valid_standard] = (
        hours.loc[valid_standard] * 60 + minutes.loc[valid_standard]
    )
    result.loc[valid_2400] = 0
    return result


def hhmm_day_shift(series):
    values = pd.to_numeric(series, errors="coerce")
    return (values == 2400).astype("int8")


for column in time_columns:
    df[column + "_Minutes"] = hhmm_to_minutes(df[column])
    df[column + "_DayShift"] = hhmm_day_shift(df[column])

display(
    df[["CRSDepTime", "CRSDepTime_Minutes", "CRSDepTime_DayShift"]].head(20)
)

# ----------------------------------------------------------------------
# Шаг 7. Плановая временная метка отправления
# ----------------------------------------------------------------------
df["ScheduledDepartureDateTime"] = (
    df["FlightDate"]
    + pd.to_timedelta(df["CRSDepTime_DayShift"], unit="D")
    + pd.to_timedelta(df["CRSDepTime_Minutes"], unit="m")
)
print("=" * 70)
print("ШАГ 7. ScheduledDepartureDateTime")
print("=" * 70)
display(df[["FlightDate", "CRSDepTime", "ScheduledDepartureDateTime"]].head())

# ----------------------------------------------------------------------
# Шаг 8. Расчётная плановая временная метка прибытия
# ----------------------------------------------------------------------
df["ScheduledArrivalDateTimeCalculated"] = (
    df["ScheduledDepartureDateTime"]
    + pd.to_timedelta(df["CRSElapsedTime"], unit="m")
)

# ----------------------------------------------------------------------
# Шаг 9. Час и часть суток планового отправления
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 9. Час и часть суток")
print("=" * 70)
df["ScheduledDepartureHour"] = (df["CRSDepTime_Minutes"] // 60).astype("Int64")


def get_day_period(hour):
    if pd.isna(hour):
        return pd.NA
    if 0 <= hour < 6:
        return "Ночь"
    if 6 <= hour < 12:
        return "Утро"
    if 12 <= hour < 18:
        return "День"
    return "Вечер"


df["ScheduledDeparturePeriod"] = (
    df["ScheduledDepartureHour"].apply(get_day_period).astype("category")
)
display(df["ScheduledDeparturePeriod"].value_counts(dropna=False))

# ----------------------------------------------------------------------
# Шаг 10. Признак выходного дня
# ----------------------------------------------------------------------
df["IsWeekend"] = df["DayOfWeek"].isin([6, 7])
display(pd.crosstab(df["DayOfWeek"], df["IsWeekend"]))

# ----------------------------------------------------------------------
# Шаг 11. Циклические признаки
# ----------------------------------------------------------------------
departure_hour_fractional = df["CRSDepTime_Minutes"] / 60
df["DepartureHourSin"] = np.sin(2 * np.pi * departure_hour_fractional / 24)
df["DepartureHourCos"] = np.cos(2 * np.pi * departure_hour_fractional / 24)
df["DayOfWeekSin"] = np.sin(2 * np.pi * (df["DayOfWeek"] - 1) / 7)
df["DayOfWeekCos"] = np.cos(2 * np.pi * (df["DayOfWeek"] - 1) / 7)

cyclical_columns = ["DepartureHourSin", "DepartureHourCos", "DayOfWeekSin", "DayOfWeekCos"]
print("=" * 70)
print("ШАГ 11. Циклические признаки (диапазон −1…1)")
print("=" * 70)
display(df[cyclical_columns].describe().round(3))

# ----------------------------------------------------------------------
# Шаг 12. Восстановление фактического времени отправления
# ----------------------------------------------------------------------
df["ActualDepartureDateTimeCalculated"] = (
    df["ScheduledDepartureDateTime"] + pd.to_timedelta(df["DepDelay"], unit="m")
)
calculated_actual_dep_minutes = (
    df["ActualDepartureDateTimeCalculated"].dt.hour * 60
    + df["ActualDepartureDateTimeCalculated"].dt.minute
)
dep_time_abs_diff = (calculated_actual_dep_minutes - df["DepTime_Minutes"]).abs()
df["DepTimeDifferenceModuloDay"] = np.minimum(dep_time_abs_diff, 1440 - dep_time_abs_diff)
print("=" * 70)
print("ШАГ 12. Проверка фактического времени отправления (разница по модулю суток)")
print("=" * 70)
display(df["DepTimeDifferenceModuloDay"].describe().round(2))

# ----------------------------------------------------------------------
# Шаг 13. Маршрут и сортировка
# ----------------------------------------------------------------------
df["Route"] = df["Origin"].astype("string") + "-" + df["Dest"].astype("string")
df = df.sort_values(
    ["ScheduledDepartureDateTime", "UniqueCarrier", "FlightNum"]
).reset_index(drop=True)

# ----------------------------------------------------------------------
# Шаг 14. Сохранение результата
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 14. Сохранение результата")
print("=" * 70)
output_csv = PROCESSED_DIR / "flights_2008_time_processed.csv"
output_parquet = PROCESSED_DIR / "flights_2008_time_processed.parquet"
df.to_csv(output_csv, index=False)
df.to_parquet(output_parquet, index=False)
print("Сохранено:", output_csv.name, "и", output_parquet.name, "| строк:", len(df))

# ======================================================================
# ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ — Вариант 1 «Внутрисуточная структура рейсов»
# ======================================================================
print("=" * 70)
print("ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ (Вариант 1) — ВНУТРИСУТОЧНАЯ СТРУКТУРА")
print("=" * 70)

valid_hour = df["ScheduledDepartureHour"].dropna()
hourly_counts = (
    df.groupby("ScheduledDepartureHour", observed=True)
      .size()
      .rename("n_flights")
      .to_frame()
)
hourly_counts["share_percent"] = (hourly_counts["n_flights"] / len(df) * 100).round(2)
display(hourly_counts)

min_hour = hourly_counts["n_flights"].idxmin()
max_hour = hourly_counts["n_flights"].idxmax()
print(f"\nЧас минимальной интенсивности: {int(min_hour):02d}:00–{int(min_hour):02d}:59 "
      f"({int(hourly_counts.loc[min_hour, 'n_flights'])} рейсов)")
print(f"Час максимальной интенсивности: {int(max_hour):02d}:00–{int(max_hour):02d}:59 "
      f"({int(hourly_counts.loc[max_hour, 'n_flights'])} рейсов)")

# Столбчатая диаграмма числа плановых отправлений по часам
plt.figure(figsize=(11, 5))
plt.bar(hourly_counts.index.astype(int), hourly_counts["n_flights"], color="steelblue")
plt.title("Число плановых отправлений по часам суток")
plt.xlabel("Плановый час отправления (местное время)")
plt.ylabel("Число рейсов")
plt.xticks(range(24))
plt.grid(axis="y", alpha=0.3)
save_figure("work_02_variant1_hourly_departures.png")

# Сравнение рабочих и выходных дней
ww = (
    df.groupby(["ScheduledDepartureHour", "IsWeekend"], observed=True)
      .size()
      .unstack(fill_value=0)
)
ww.columns = ["Рабочие дни", "Выходные"]
ww["Рабочие дни, доля %"] = (ww["Рабочие дни"] / ww["Рабочие дни"].sum() * 100).round(2)
ww["Выходные, доля %"] = (ww["Выходные"] / ww["Выходные"].sum() * 100).round(2)
print("\nРаспределение по часам: рабочие дни vs выходные (число и доля внутри группы):")
display(ww)

plt.figure(figsize=(11, 5))
plt.plot(ww.index.astype(int), ww["Рабочие дни, доля %"], marker="o", label="Рабочие дни")
plt.plot(ww.index.astype(int), ww["Выходные, доля %"], marker="s", label="Выходные")
plt.title("Внутрисуточный профиль плановых отправлений: рабочие и выходные дни")
plt.xlabel("Плановый час отправления (местное время)")
plt.ylabel("Доля рейсов внутри группы, %")
plt.xticks(range(24))
plt.legend()
plt.grid(alpha=0.3)
save_figure("work_02_variant1_weekday_weekend.png")

# Доля рейсов в каждой части суток
period_share = df["ScheduledDeparturePeriod"].value_counts(normalize=True).mul(100).round(2)
print("\nДоля рейсов по частям суток (%):")
display(period_share)

# Сохранение таблиц варианта и проверок
time_validation_table.to_csv(REPORT_DIR / "work_02_time_validation.csv", index=False)
hourly_counts.to_csv(REPORT_DIR / "work_02_variant1_hourly.csv")
ww.to_csv(REPORT_DIR / "work_02_variant1_weekday_weekend.csv")
pd.DataFrame([{
    "invalid_dates": invalid_date_count,
    "day_of_week_mismatch": mismatch_count,
    "min_hour": int(min_hour),
    "max_hour": int(max_hour),
    "min_hour_count": int(hourly_counts.loc[min_hour, "n_flights"]),
    "max_hour_count": int(hourly_counts.loc[max_hour, "n_flights"]),
    "rows": len(df),
}]).to_csv(REPORT_DIR / "work_02_summary.csv", index=False, encoding="utf-8-sig")

print("\n[сохранено] work_02_time_validation.csv, work_02_variant1_hourly.csv,")
print("            work_02_variant1_weekday_weekend.csv, work_02_summary.csv")
print("[сохранено] figures: work_02_variant1_hourly_departures.png, work_02_variant1_weekday_weekend.png")
