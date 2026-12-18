# -*- coding: utf-8 -*-
"""
Работа № 3. Контроль качества и логической согласованности данных.
Вариант 4 — Дубликаты (9-й по кругу из 5 = вариант 4).

Запуск:  python work_03.py
Вход:    ../data/processed/flights_2008_time_processed.parquet
Выход:   ../data/processed/flights_2008_quality_checked.parquet
         ../data/processed/flights_2008_analysis_sample.parquet
         ../reports/work_03_*.csv
         ../figures/work_03_*.png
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
# Шаг 1. Загрузка преобразованных данных
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 1. Загрузка преобразованных данных (результат работы № 2)")
print("=" * 70)
df = pd.read_parquet(PROCESSED_DIR / "flights_2008_time_processed.parquet")
df["FlightDate"] = pd.to_datetime(df["FlightDate"], errors="coerce")
print("Размер таблицы:", df.shape)

# ----------------------------------------------------------------------
# Шаг 2. Таблица результатов проверок
# ----------------------------------------------------------------------
quality_results = []


def register_check(check_name, mask, severity, description):
    quality_results.append({
        "check": check_name,
        "severity": severity,
        "violations": int(mask.sum()),
        "share_percent": float(mask.mean() * 100),
        "description": description,
    })


# ----------------------------------------------------------------------
# Шаг 3. Проверка календарных диапазонов
# ----------------------------------------------------------------------
invalid_month = ~df["Month"].between(1, 12)
invalid_day_of_week = ~df["DayOfWeek"].between(1, 7)
invalid_day_of_month = ~df["DayofMonth"].between(1, 31)

register_check("invalid_month", invalid_month, "error", "Месяц вне диапазона 1–12")
register_check("invalid_day_of_week", invalid_day_of_week, "error", "День недели вне диапазона 1–7")
register_check("invalid_day_of_month", invalid_day_of_month, "error", "День месяца вне диапазона 1–31")

# ----------------------------------------------------------------------
# Шаг 4. Проверка бинарных полей
# ----------------------------------------------------------------------
invalid_cancelled = ~df["Cancelled"].isin([0, 1])
invalid_diverted = ~df["Diverted"].isin([0, 1])

register_check("invalid_cancelled", invalid_cancelled, "error", "Cancelled должно принимать 0 или 1")
register_check("invalid_diverted", invalid_diverted, "error", "Diverted должно принимать 0 или 1")

# ----------------------------------------------------------------------
# Шаг 5. Проверка расстояния и продолжительности
# ----------------------------------------------------------------------
invalid_distance = df["Distance"].notna() & (df["Distance"] <= 0)
invalid_scheduled_elapsed = df["CRSElapsedTime"].notna() & (df["CRSElapsedTime"] <= 0)
invalid_actual_elapsed = df["ActualElapsedTime"].notna() & (df["ActualElapsedTime"] <= 0)
invalid_air_time = df["AirTime"].notna() & (df["AirTime"] <= 0)
negative_taxi_in = df["TaxiIn"].notna() & (df["TaxiIn"] < 0)
negative_taxi_out = df["TaxiOut"].notna() & (df["TaxiOut"] < 0)

register_check("invalid_distance", invalid_distance, "error", "Расстояние должно быть положительным")
register_check("invalid_scheduled_elapsed", invalid_scheduled_elapsed, "error", "Плановая продолжительность должна быть положительной")
register_check("invalid_actual_elapsed", invalid_actual_elapsed, "error", "Фактическая продолжительность должна быть положительной")
register_check("invalid_air_time", invalid_air_time, "error", "Время в воздухе должно быть положительным для выполненного рейса")
register_check("negative_taxi_in", negative_taxi_in, "error", "TaxiIn не может быть отрицательным")
register_check("negative_taxi_out", negative_taxi_out, "error", "TaxiOut не может быть отрицательным")

# ----------------------------------------------------------------------
# Шаг 6. Проверка аэропортов
# ----------------------------------------------------------------------
same_origin_destination = df["Origin"].notna() & df["Dest"].notna() & (df["Origin"] == df["Dest"])
missing_origin = df["Origin"].isna()
missing_destination = df["Dest"].isna()

register_check("same_origin_destination", same_origin_destination, "warning",
               "Аэропорт отправления совпадает с аэропортом назначения")
register_check("missing_origin", missing_origin, "error", "Отсутствует аэропорт отправления")
register_check("missing_destination", missing_destination, "error", "Отсутствует аэропорт назначения")

# ----------------------------------------------------------------------
# Шаг 7. Проверка согласованности продолжительности
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 7. Баланс продолжительности: ActualElapsedTime − (TaxiOut + AirTime + TaxiIn)")
print("=" * 70)
df["ElapsedBalance"] = df["ActualElapsedTime"] - (df["TaxiOut"] + df["AirTime"] + df["TaxiIn"])
completed_mask = (df["Cancelled"] == 0) & (df["Diverted"] == 0)
elapsed_balance_violation = (
    completed_mask & df["ElapsedBalance"].notna() & (df["ElapsedBalance"].abs() > 2)
)
register_check("elapsed_balance_violation", elapsed_balance_violation, "warning",
               "Фактическая продолжительность не согласуется с AirTime, TaxiOut и TaxiIn")

display(
    df.loc[completed_mask, "ElapsedBalance"]
      .describe(percentiles=[0.01, 0.05, 0.95, 0.99])
      .round(2)
)

plt.figure(figsize=(10, 4))
df.loc[completed_mask, "ElapsedBalance"].hist(bins=41)
plt.title("Распределение балансового остатка продолжительности")
plt.xlabel("Остаток, мин")
plt.ylabel("Число рейсов")
save_figure("work_03_elapsed_balance.png")

# ----------------------------------------------------------------------
# Шаг 8. Проверка связи задержек
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 8. Баланс задержек: ArrDelay − (DepDelay + ActualElapsedTime − CRSElapsedTime)")
print("=" * 70)
df["DelayBalance"] = df["ArrDelay"] - (df["DepDelay"] + df["ActualElapsedTime"] - df["CRSElapsedTime"])
delay_balance_violation = (
    completed_mask & df["DelayBalance"].notna() & (df["DelayBalance"].abs() > 2)
)
register_check("delay_balance_violation", delay_balance_violation, "warning",
               "ArrDelay не согласуется с DepDelay и продолжительностью рейса")

display(
    df.loc[completed_mask, "DelayBalance"]
      .describe(percentiles=[0.01, 0.05, 0.95, 0.99])
      .round(2)
)

plt.figure(figsize=(10, 4))
df.loc[completed_mask, "DelayBalance"].hist(bins=41)
plt.title("Распределение балансового остатка задержки")
plt.xlabel("Остаток, мин")
plt.ylabel("Число рейсов")
save_figure("work_03_delay_balance.png")

# ----------------------------------------------------------------------
# Шаг 9. Показатель изменения задержки
# ----------------------------------------------------------------------
df["DelayChangeDuringFlight"] = df["ArrDelay"] - df["DepDelay"]

# ----------------------------------------------------------------------
# Шаг 10. Проверка отменённых рейсов
# ----------------------------------------------------------------------
cancelled_mask = df["Cancelled"] == 1
cancelled_with_arrival_time = cancelled_mask & df["ArrTime"].notna()
cancelled_with_air_time = cancelled_mask & df["AirTime"].notna()
cancelled_without_code = cancelled_mask & df["CancellationCode"].isna()
noncancelled_with_code = (df["Cancelled"] == 0) & df["CancellationCode"].notna()

register_check("cancelled_with_arrival_time", cancelled_with_arrival_time, "warning",
               "У отменённого рейса указано фактическое время прибытия")
register_check("cancelled_with_air_time", cancelled_with_air_time, "warning",
               "У отменённого рейса указано время в воздухе")
register_check("cancelled_without_code", cancelled_without_code, "warning",
               "У отменённого рейса отсутствует код причины")
register_check("noncancelled_with_code", noncancelled_with_code, "warning",
               "Код отмены указан у неотменённого рейса")

# ----------------------------------------------------------------------
# Шаг 11. Проверка перенаправленных рейсов
# ----------------------------------------------------------------------
diverted_mask = df["Diverted"] == 1
diverted_with_normal_arrival_delay = diverted_mask & df["ArrDelay"].notna()
cancelled_and_diverted = (df["Cancelled"] == 1) & (df["Diverted"] == 1)

register_check("diverted_with_arrival_delay", diverted_with_normal_arrival_delay, "information",
               "У перенаправленного рейса заполнена ArrDelay")
register_check("cancelled_and_diverted", cancelled_and_diverted, "warning",
               "Рейс одновременно помечен отменённым и перенаправленным")

# ----------------------------------------------------------------------
# Шаг 12. Проверка причин задержки
# ----------------------------------------------------------------------
delay_reason_columns = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]

negative_delay_reason = (df[delay_reason_columns] < 0).any(axis=1)
register_check("negative_delay_reason", negative_delay_reason, "error",
               "Компонента причины задержки не может быть отрицательной")

df["DelayReasonSum"] = df[delay_reason_columns].sum(axis=1, min_count=1)
df["DelayReasonBalance"] = df["ArrDelay"] - df["DelayReasonSum"]

reason_available = df[delay_reason_columns].notna().any(axis=1)
print("=" * 70)
print("ШАГ 12. Причины задержки (строки, где причины заполнены)")
print("=" * 70)
display(df.loc[reason_available, ["ArrDelay", "DelayReasonSum", "DelayReasonBalance"]].describe().round(2))

# ----------------------------------------------------------------------
# Шаг 13. Проверка полных дубликатов
# ----------------------------------------------------------------------
full_duplicate_mask = df.duplicated(keep=False)
register_check("full_duplicates", full_duplicate_mask, "warning", "Полностью повторяющиеся строки")
print("=" * 70)
print("ШАГ 13. Полные дубликаты")
print("=" * 70)
print("Число строк, входящих в полные дубликаты:", int(full_duplicate_mask.sum()))

# ----------------------------------------------------------------------
# Шаг 14. Проверка частичных дубликатов
# ----------------------------------------------------------------------
key_columns = ["Year", "Month", "DayofMonth", "UniqueCarrier", "FlightNum", "Origin", "Dest", "CRSDepTime"]
key_duplicate_mask = df.duplicated(subset=key_columns, keep=False)
register_check("possible_key_duplicates", key_duplicate_mask, "warning",
               "Повтор по предполагаемому составному ключу")
print("=" * 70)
print("ШАГ 14. Частичные дубликаты (составной ключ)")
print("=" * 70)
print("Строк, входящих в повторы по составному ключу:", int(key_duplicate_mask.sum()))
if key_duplicate_mask.sum():
    display(df.loc[key_duplicate_mask].sort_values(key_columns).head(50))

# ----------------------------------------------------------------------
# Шаг 15. Проверка экстремальных значений
# ----------------------------------------------------------------------
extreme_departure_delay = df["DepDelay"].notna() & (df["DepDelay"].abs() > 24 * 60)
extreme_arrival_delay = df["ArrDelay"].notna() & (df["ArrDelay"].abs() > 24 * 60)
extreme_taxi_out = df["TaxiOut"].notna() & (df["TaxiOut"] > 180)

register_check("extreme_departure_delay", extreme_departure_delay, "warning",
               "Модуль задержки отправления превышает 24 часа")
register_check("extreme_arrival_delay", extreme_arrival_delay, "warning",
               "Модуль задержки прибытия превышает 24 часа")
register_check("extreme_taxi_out", extreme_taxi_out, "warning", "Время TaxiOut превышает 180 минут")

# ----------------------------------------------------------------------
# Шаг 16. Итоговая таблица качества
# ----------------------------------------------------------------------
floor = df["FlightDate"].min()
quality_table = pd.DataFrame(quality_results).sort_values(
    ["severity", "violations"], ascending=[True, False]
)
print("=" * 70)
print("ШАГ 16. ИТОГОВАЯ ТАБЛИЦА КАЧЕСТВА")
print("=" * 70)
display(quality_table)
quality_table.to_csv(REPORT_DIR / "work_03_quality_checks.csv", index=False)

# ----------------------------------------------------------------------
# Шаг 17. Флаги качества строки
# ----------------------------------------------------------------------
df["HasCriticalError"] = (
    invalid_month | invalid_day_of_week | invalid_day_of_month
    | invalid_cancelled | invalid_diverted | invalid_distance
    | invalid_scheduled_elapsed | negative_taxi_in | negative_taxi_out
    | missing_origin | missing_destination | negative_delay_reason
)

df["HasQualityWarning"] = (
    same_origin_destination | elapsed_balance_violation | delay_balance_violation
    | cancelled_with_arrival_time | cancelled_with_air_time | cancelled_without_code
    | noncancelled_with_code | cancelled_and_diverted
    | full_duplicate_mask | key_duplicate_mask
    | extreme_departure_delay | extreme_arrival_delay | extreme_taxi_out
)

print("=" * 70)
print("ШАГ 17. ФЛАГИ КАЧЕСТВА")
print("=" * 70)
print("Строк с критической ошибкой:", int(df["HasCriticalError"].sum()))
print("Строк с предупреждением:", int(df["HasQualityWarning"].sum()))

# ----------------------------------------------------------------------
# Шаг 18. Аналитическая выборка
# ----------------------------------------------------------------------
analysis_df = df.loc[
    (df["Cancelled"] == 0)
    & (df["Diverted"] == 0)
    & df["ArrDelay"].notna()
    & df["DepDelay"].notna()
    & ~df["HasCriticalError"]
].copy()
print("=" * 70)
print("ШАГ 18. АНАЛИТИЧЕСКАЯ ВЫБОРКА")
print("=" * 70)
print("Размер исходной таблицы:", df.shape)
print("Размер аналитической выборки:", analysis_df.shape)
print("Исключено отменённых:", int((df["Cancelled"] == 1).sum()))
print("Исключено перенаправленных:", int((df["Diverted"] == 1).sum()))
print("Исключено из-за пропусков ArrDelay/DepDelay:",
      int(((df["Cancelled"] == 0) & (df["Diverted"] == 0) & (df["ArrDelay"].isna() | df["DepDelay"].isna())).sum()))
print("Исключено из-за критических ошибок:", int(df["HasCriticalError"].sum()))

# ----------------------------------------------------------------------
# Шаг 19. Сохранение результатов
# ----------------------------------------------------------------------
df.to_parquet(PROCESSED_DIR / "flights_2008_quality_checked.parquet", index=False)
analysis_df.to_parquet(PROCESSED_DIR / "flights_2008_analysis_sample.parquet", index=False)
print("=" * 70)
print("ШАГ 19. СОХРАНЕНИЕ")
print("=" * 70)
print("Сохранено: flights_2008_quality_checked.parquet —", df.shape)
print("Сохранено: flights_2008_analysis_sample.parquet —", analysis_df.shape)

# ----------------------------------------------------------------------
# ЖУРНАЛ ОБРАБОТКИ
# ----------------------------------------------------------------------
journal = pd.DataFrame([
    {"Этап": 1, "Проверка или преобразование": "Недопустимый месяц", "Число затронутых строк": int(invalid_month.sum()),
     "Принятое решение": "Исключить из аналитической выборки", "Обоснование": "Невозможно определить дату"},
    {"Этап": 2, "Проверка или преобразование": "День недели вне диапазона 1–7", "Число затронутых строк": int(invalid_day_of_week.sum()),
     "Принятое решение": "Исключить из аналитической выборки", "Обоснование": "Некорректный календарный признак"},
    {"Этап": 3, "Проверка или преобразование": "День месяца вне диапазона 1–31", "Число затронутых строк": int(invalid_day_of_month.sum()),
     "Принятое решение": "Исключить из аналитической выборки", "Обоснование": "Некорректный календарный признак"},
    {"Этап": 4, "Проверка или преобразование": "Недопустимые значения Cancelled / Diverted", "Число затронутых строк": int((invalid_cancelled | invalid_diverted).sum()),
     "Принятое решение": "Исключить из аналитической выборки", "Обоснование": "Статус рейса не определён"},
    {"Этап": 5, "Проверка или преобразование": "Расстояние/продолжительность ≤ 0, отрицательные TaxiIn/TaxiOut", "Число затронутых строк": int((invalid_distance | invalid_scheduled_elapsed | invalid_actual_elapsed | invalid_air_time | negative_taxi_in | negative_taxi_out).sum()),
     "Принятое решение": "Исключить из аналитической выборки (HasCriticalError)", "Обоснование": "Физически недопустимые значения"},
    {"Этап": 6, "Проверка или преобразование": "Отсутствует Origin / Dest", "Число затронутых строк": int((missing_origin | missing_destination).sum()),
     "Принятое решение": "Исключить из аналитической выборки", "Обоснование": "Невозможно определить маршрут"},
    {"Этап": 7, "Проверка или преобразование": "Баланс продолжительности |остаток| > 2 мин", "Число затронутых строк": int(elapsed_balance_violation.sum()),
     "Принятое решение": "Пометить (HasQualityWarning), не удалять", "Обоснование": "Возможна минутная точность/округление"},
    {"Этап": 8, "Проверка или преобразование": "Баланс задержек |остаток| > 2 мин", "Число затронутых строк": int(delay_balance_violation.sum()),
     "Принятое решение": "Пометить (HasQualityWarning), не удалять", "Обоснование": "Возможное влияние часовых поясов/округления"},
    {"Этап": 9, "Проверка или преобразование": "Отменённый рейс без ArrTime / ArrTime у отменённого", "Число затронутых строк": int(cancelled_with_arrival_time.sum()),
     "Принятое решение": "Сохранить; отменённые исключены из анализа задержек", "Обоснование": "Структурный пропуск"},
    {"Этап": 10, "Проверка или преобразование": "Полные дубликаты", "Число затронутых строк": int(full_duplicate_mask.sum()),
     "Принятое решение": "Пометить; не удалять автоматически", "Обоснование": "Требует проверки причины повтора"},
    {"Этап": 11, "Проверка или преобразование": "Повторы по составному ключу", "Число затронутых строк": int(key_duplicate_mask.sum()),
     "Принятое решение": "Пометить; не удалять автоматически", "Обоснование": "Требует проверки причины повтора"},
    {"Этап": 12, "Проверка или преобразование": "Экстремальные значения (|задержка|>24 ч, TaxiOut>180 мин)", "Число затронутых строк": int((extreme_departure_delay | extreme_arrival_delay | extreme_taxi_out).sum()),
     "Принятое решение": "Пометить, не удалять", "Обоснование": "Возможное редкое событие, а не ошибка"},
])
journal.to_csv(REPORT_DIR / "work_03_processing_journal.csv", index=False, encoding="utf-8-sig")

summary3 = pd.DataFrame([{
    "rows_all": len(df),
    "rows_analysis": len(analysis_df),
    "has_critical_error": int(df["HasCriticalError"].sum()),
    "has_quality_warning": int(df["HasQualityWarning"].sum()),
    "cancelled": int((df["Cancelled"] == 1).sum()),
    "diverted": int((df["Diverted"] == 1).sum()),
}])
summary3.to_csv(REPORT_DIR / "work_03_summary.csv", index=False, encoding="utf-8-sig")

# ======================================================================
# ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ — Вариант 4 «Дубликаты»
# ======================================================================
print("=" * 70)
print("ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ (Вариант 4) — ДУБЛИКАТЫ")
print("=" * 70)

dup_rows = []
dup_rows.append({"what": "Полные дубликаты (все поля совпадают)", "rows": int(full_duplicate_mask.sum())})
dup_rows.append({"what": "Повторы по составному ключу (дата+перевозчик+номер+Origin+Dest+CRSDepTime)", "rows": int(key_duplicate_mask.sum())})

near_key = [c for c in key_columns if c != "CRSDepTime"]
near_duplicate_mask = df.duplicated(subset=near_key, keep=False)
dup_rows.append({"what": "Совпадение по ключу без CRSDepTime (дата+перевозчик+номер+Origin+Dest)", "rows": int(near_duplicate_mask.sum())})
dup_table = pd.DataFrame(dup_rows)
display(dup_table)

print("\nПримеры полных дубликатов:")
display(df.loc[full_duplicate_mask].head(10) if full_duplicate_mask.sum() else "нет")

if near_duplicate_mask.sum():
    near_examples = df.loc[near_duplicate_mask].sort_values(near_key)
    cols_show = near_key + ["CRSDepTime", "DepTime", "ArrTime", "Cancelled", "Diverted", "ArrDelay"]
    print("\nПримеры совпадений по ключу без CRSDepTime (различающиеся плановые времена):")
    display(near_examples[cols_show].head(30))

    # Какие поля различаются внутри таких групп
    differing = {}
    for _, group in near_examples.groupby(near_key, dropna=False):
        if len(group) > 1:
            for column in df.columns:
                if group[column].nunique(dropna=False) > 1:
                    differing[column] = differing.get(column, 0) + 1
    differing_table = (
        pd.Series(differing, name="groups_with_differences")
        .sort_values(ascending=False)
        .to_frame()
    )
    print("\nПоля, различающиеся внутри групп совпадения по ключу без CRSDepTime:")
    display(differing_table.head(20))
    differing_table.to_csv(REPORT_DIR / "work_03_variant4_differing_fields.csv")
else:
    differing_table = pd.DataFrame()
    print("Совпадений по ключу без CRSDepTime нет.")

dup_table.to_csv(REPORT_DIR / "work_03_variant4_duplicates.csv", index=False, encoding="utf-8-sig")

# Правило автоматического удаления (формулировка для отчёта)
rule = pd.DataFrame([{
    "Правило": ("Автоматически удалять строку можно только если она полный дубликат "
                "(совпадают ВСЕ поля) И повтор не имеет эксплуатационного объяснения; "
                "при повторе по составному ключу с различающимися полями удаление запрещено — "
                "сначала сравнение полей и выяснение причины."),
    "Когда авт. удаление опасно": ("1) совпадает ключ, но различаются фактические поля "
                                   "(время, борт, задержка) — это могут быть разные рейсы или исправленная запись; "
                                   "2) расходятся статусы Cancelled/Diverted; "
                                   "3) различаются ArrDelay/DepDelay"),
}])
rule.to_csv(REPORT_DIR / "work_03_variant4_rule.csv", index=False, encoding="utf-8-sig")
print("\nПравило автоматического удаления (вариант 4):")
display(rule)

print("\n[сохранено] work_03_quality_checks.csv, work_03_processing_journal.csv, work_03_summary.csv,")
print("            work_03_variant4_duplicates.csv, work_03_variant4_rule.csv")
