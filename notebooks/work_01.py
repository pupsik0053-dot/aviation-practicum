# -*- coding: utf-8 -*-
"""
Работа № 1. Первичный аудит и составление паспорта набора данных.
Вариант 1 — Перевозчики (№ по списку 9: 9-й вариант по кругу из 4 = вариант 1).

Запуск:  python work_01.py
Данные:  ../data/flights_2008.csv  (учебная выборка 70 000 рейсов за 2008 год)
"""

from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 150)
pd.set_option("display.max_rows", 200)


def display(obj):
    """Замена IPython display() для обычного скрипта."""
    if hasattr(obj, "to_string"):
        print(obj.to_string())
    else:
        print(obj)


NOTEBOOK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = NOTEBOOK_DIR.parent
DATA_PATH = PROJECT_DIR / "data" / "flights_2008.csv"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Шаг 1. Загрузка файла и общий размер
# ----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH, low_memory=False)

print("=" * 70)
print("ШАГ 1. Размер таблицы")
print("=" * 70)
print("Число строк (рейсов):", df.shape[0])
print("Число столбцов (признаков):", df.shape[1])
print()
print("Первые 5 строк:")
display(df.head())
print()
print("Последние 5 строк:")
display(df.tail())

# ----------------------------------------------------------------------
# Шаг 2. Проверка наличия обязательных полей
# ----------------------------------------------------------------------
required_columns = {
    "Year", "Month", "DayofMonth", "DayOfWeek",
    "DepTime", "CRSDepTime", "ArrTime", "CRSArrTime",
    "UniqueCarrier", "FlightNum", "TailNum",
    "ActualElapsedTime", "CRSElapsedTime", "AirTime",
    "ArrDelay", "DepDelay", "Origin", "Dest", "Distance",
    "TaxiIn", "TaxiOut", "Cancelled", "CancellationCode",
    "Diverted", "CarrierDelay", "WeatherDelay", "NASDelay",
    "SecurityDelay", "LateAircraftDelay"
}
missing_columns = required_columns - set(df.columns)
print("=" * 70)
print("ШАГ 2. Проверка обязательных полей")
print("=" * 70)
if missing_columns:
    print("Отсутствуют обязательные поля:", sorted(missing_columns))
else:
    print("Все обязательные поля присутствуют.")

# ----------------------------------------------------------------------
# Шаг 3. Типы данных и объём памяти
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 3. Типы данных")
print("=" * 70)
df.info(show_counts=True)

type_table = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str).values
})
display(type_table)

# ----------------------------------------------------------------------
# Шаг 4. Оценка используемой памяти
# ----------------------------------------------------------------------
memory_bytes = df.memory_usage(deep=True).sum()
print("=" * 70)
print("ШАГ 4. Память")
print("=" * 70)
print(f"Объём памяти: {memory_bytes / 1024**2:.2f} Мбайт")

memory_by_column = (
    df.memory_usage(deep=True)
      .sort_values(ascending=False)
      .rename("bytes")
      .to_frame()
)
memory_by_column["megabytes"] = memory_by_column["bytes"] / 1024**2
display(memory_by_column.head(10))

# ----------------------------------------------------------------------
# Шаг 5. Таблица пропусков
# ----------------------------------------------------------------------
missing_table = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_share_percent": df.isna().mean() * 100
}).sort_values("missing_share_percent", ascending=False)
print("=" * 70)
print("ШАГ 5. Пропуски (по убыванию доли)")
print("=" * 70)
display(missing_table.round(2))

# ----------------------------------------------------------------------
# Шаг 6. Число уникальных значений
# ----------------------------------------------------------------------
unique_table = pd.DataFrame({
    "unique_count": df.nunique(dropna=True),
    "missing_count": df.isna().sum()
}).sort_values("unique_count")
print("=" * 70)
print("ШАГ 6. Число уникальных значений")
print("=" * 70)
display(unique_table)
print("Авиакомпаний:", df["UniqueCarrier"].nunique())
print("Воздушных судов (TailNum):", df["TailNum"].nunique())
print("Аэропортов отправления:", df["Origin"].nunique())
print("Аэропортов назначения:", df["Dest"].nunique())
airports = set(df["Origin"].dropna()) | set(df["Dest"].dropna())
print("Всего различных аэропортов:", len(airports))

# ----------------------------------------------------------------------
# Шаг 7. Признак маршрута
# ----------------------------------------------------------------------
df["Route"] = (
    df["Origin"].astype("string") + "-" + df["Dest"].astype("string")
)
print("Число направленных маршрутов:", df["Route"].nunique())

origin_text = df["Origin"].astype("string")
dest_text = df["Dest"].astype("string")
df["AirportPair"] = np.where(
    origin_text <= dest_text,
    origin_text + "-" + dest_text,
    dest_text + "-" + origin_text
)
print("Число ненаправленных пар аэропортов:", pd.Series(df["AirportPair"]).nunique())

# ----------------------------------------------------------------------
# Шаг 8. Частотный анализ категориальных признаков
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 8. Частотный анализ категориальных признаков")
print("=" * 70)
print("\nТоп-20 перевозчиков (абсолютное число рейсов):")
display(df["UniqueCarrier"].value_counts(dropna=False).head(20))
print("\nТоп-20 аэропортов отправления:")
display(df["Origin"].value_counts(dropna=False).head(20))
print("\nТоп-20 аэропортов назначения:")
display(df["Dest"].value_counts(dropna=False).head(20))
print("\nТоп-20 направленных маршрутов:")
display(df["Route"].value_counts(dropna=False).head(20))

carrier_share = (
    df["UniqueCarrier"]
    .value_counts(normalize=True, dropna=False)
    .mul(100)
    .round(2)
)
print("\nДоля перевозчика в наборе (%):")
display(carrier_share)

# ----------------------------------------------------------------------
# Шаг 9. Первичная описательная статистика
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 9. Описательная статистика (describe)")
print("=" * 70)
numeric_summary = df.select_dtypes(include=[np.number]).describe().T
display(numeric_summary.round(2))

# ----------------------------------------------------------------------
# Шаг 10. Анализ статусов рейсов
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 10. Статусы рейсов")
print("=" * 70)
status_table = pd.crosstab(df["Cancelled"], df["Diverted"], margins=True)
display(status_table)
cancelled_share = df["Cancelled"].mean() * 100
diverted_share = df["Diverted"].mean() * 100
print(f"Доля отменённых рейсов: {cancelled_share:.2f}%")
print(f"Доля перенаправленных рейсов: {diverted_share:.2f}%")

# ----------------------------------------------------------------------
# Шаг 11. Исследование пропусков в зависимости от статуса
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 11. Пропуски в зависимости от статуса")
print("=" * 70)
fields_for_missing_analysis = [
    "DepTime", "ArrTime", "ActualElapsedTime", "AirTime",
    "ArrDelay", "DepDelay", "TaxiIn", "TaxiOut", "CancellationCode"
]
missing_by_status = (
    df.groupby(["Cancelled", "Diverted"])[fields_for_missing_analysis]
      .agg(lambda column: column.isna().mean() * 100)
      .round(2)
)
display(missing_by_status)

# ----------------------------------------------------------------------
# Шаг 12. Проверка возможного составного ключа
# ----------------------------------------------------------------------
print("=" * 70)
print("ШАГ 12. Проверка возможного составного ключа")
print("=" * 70)
possible_key = [
    "Year", "Month", "DayofMonth", "UniqueCarrier", "FlightNum",
    "Origin", "Dest", "CRSDepTime"
]
duplicate_key_count = df.duplicated(subset=possible_key, keep=False).sum()
print("Строк, повторяющихся по возможному составному ключу:", duplicate_key_count)

if duplicate_key_count:
    duplicate_examples = (
        df.loc[df.duplicated(subset=possible_key, keep=False)]
          .sort_values(possible_key)
    )
    display(duplicate_examples.head(30))
else:
    print("Повторов по возможному составному ключу не обнаружено.")

# ======================================================================
# ПАСПОРТ НАБОРА ДАННЫХ
# ======================================================================
print("=" * 70)
print("ПАСПОРТ НАБОРА ДАННЫХ")
print("=" * 70)

field_catalog = {
    "Year": ("календарный", "год", "до рейса", "Год выполнения рейса"),
    "Month": ("календарный", "месяц (1–12)", "до рейса", "Месяц выполнения"),
    "DayofMonth": ("календарный", "день месяца (1–31)", "до рейса", "Число месяца"),
    "DayOfWeek": ("календарный", "день недели (1=пн…7=вс)", "до рейса", "День недели"),
    "DepTime": ("фактическое время", "HHMM", "после отправления", "Не обычное число: 1300 = 13:00"),
    "CRSDepTime": ("плановое время", "HHMM", "до рейса", "Плановое время отправления (расписание)"),
    "ArrTime": ("фактическое время", "HHMM", "после прибытия", "Фактическое время прибытия"),
    "CRSArrTime": ("плановое время", "HHMM", "до рейса", "Плановое время прибытия (расписание)"),
    "UniqueCarrier": ("идентификационный (категориальный)", "код", "до рейса", "Код перевозчика"),
    "FlightNum": ("идентификационный", "номер", "до рейса", "Номер рейса; не количественная величина"),
    "TailNum": ("идентификационный", "номер борта", "до рейса", "Бортовой номер ВС"),
    "ActualElapsedTime": ("фактическое", "мин", "после прибытия", "Фактическая продолжительность рейса"),
    "CRSElapsedTime": ("плановое", "мин", "до рейса", "Плановая продолжительность рейса"),
    "AirTime": ("фактическое", "мин", "после прибытия", "Время в воздухе"),
    "ArrDelay": ("результативное", "мин", "после прибытия", "Задержка прибытия; может быть отрицательной"),
    "DepDelay": ("результативное", "мин", "после отправления", "Задержка отправления; может быть отрицательной"),
    "Origin": ("категориальный (плановый)", "код аэропорта", "до рейса", "Аэропорт отправления"),
    "Dest": ("категориальный (плановый)", "код аэропорта", "до рейса", "Аэропорт назначения"),
    "Distance": ("плановый", "мили", "до рейса", "Расстояние между аэропортами"),
    "TaxiIn": ("фактическое", "мин", "после прибытия", "Руление после посадки"),
    "TaxiOut": ("фактическое", "мин", "после отправления", "Руление перед взлётом"),
    "Cancelled": ("результативное", "индикатор 0/1", "после рейса", "Признак отмены рейса"),
    "CancellationCode": ("результативное (категориальное)", "код", "после отмены", "Код причины отмены; только для отменённых"),
    "Diverted": ("результативное", "индикатор 0/1", "после рейса", "Признак перенаправления рейса"),
    "CarrierDelay": ("результативное (причина)", "мин", "после прибытия", "Задержка по вине перевозчика; только для задержанных"),
    "WeatherDelay": ("результативное (причина)", "мин", "после прибытия", "Задержка из-за погоды"),
    "NASDelay": ("результативное (причина)", "мин", "после прибытия", "Задержка системы УВД (NAS)"),
    "SecurityDelay": ("результативное (причина)", "мин", "после прибытия", "Задержка из-за безопасности"),
    "LateAircraftDelay": ("результативное (причина)", "мин", "после прибытия", "Задержка из-за позднего прибытия борта"),
}

passport_rows = []
missing_share = (df.isna().mean() * 100).round(2)
for column in df.columns:
    if column in field_catalog:
        content_type, unit, availability, comment = field_catalog[column]
    else:
        content_type, unit, availability, comment = ("производный", "", "", "Создан в работе № 1")
    passport_rows.append({
        "Поле": column,
        "Содержательный тип": content_type,
        "Программный тип": str(df[column].dtype),
        "Единица измерения": unit,
        "Момент доступности": availability,
        "Пропуски, %": missing_share[column],
        "Комментарий": comment,
    })
passport = pd.DataFrame(passport_rows)
display(passport)

# ======================================================================
# ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ — Вариант 1 «Перевозчики»
# ======================================================================
print("=" * 70)
print("ИНДИВИДУАЛЬНОЕ ЗАДАНИЕ (Вариант 1) — ПЕРЕВОЗЧИКИ")
print("=" * 70)

carrier_counts = df["UniqueCarrier"].value_counts(dropna=False)
print("\n1. Число рейсов каждого перевозчика:")
display(carrier_counts)

print("\n2. Доля перевозчика в наборе (%):")
display(carrier_share)

unique_tails = df.groupby("UniqueCarrier")["TailNum"].nunique()
print("\n3. Число используемых воздушных судов (уникальных TailNum) по перевозчикам:")
display(unique_tails)

tail_missing = (
    df.groupby("UniqueCarrier")["TailNum"]
    .apply(lambda s: s.isna().mean() * 100)
    .round(2)
    .sort_values(ascending=False)
)
print("\n4. Доля пропусков TailNum по перевозчикам (%):")
display(tail_missing)

total_missing_tail = df["TailNum"].isna().mean() * 100
print(f"\n5. Общая доля строк без TailNum: {total_missing_tail:.2f}%")
print("Вывод: идентификация ВС по TailNum почти полная; наибольшие пропуски — у", tail_missing.index[0],
      f"({tail_missing.iloc[0]:.2f}%).")

# ======================================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В reports/
# ======================================================================
passport.to_csv(REPORT_DIR / "work_01_passport.csv", index=False)
missing_table.reset_index().rename(columns={"index": "Поле"}).to_csv(
    REPORT_DIR / "work_01_missing.csv", index=False
)
carrier_summary = pd.DataFrame({
    "n_flights": carrier_counts,
    "share_percent": carrier_share,
    "n_tails": unique_tails,
    "tail_missing_percent": tail_missing,
})
carrier_summary.to_csv(REPORT_DIR / "work_01_carriers.csv")
missing_by_status.reset_index().to_csv(
    REPORT_DIR / "work_01_missing_by_status.csv", index=False
)

summary = pd.DataFrame([{
    "n_rows": len(df),
    "n_columns": df.shape[1],
    "memory_mb": round(memory_bytes / 1024**2, 2),
    "cancelled_share_percent": round(cancelled_share, 2),
    "diverted_share_percent": round(diverted_share, 2),
    "n_carriers": int(df["UniqueCarrier"].nunique()),
    "n_tails": int(df["TailNum"].nunique()),
    "n_airports": len(airports),
    "n_routes": int(df["Route"].nunique()),
    "key_duplicates": int(duplicate_key_count),
}])
summary.to_csv(REPORT_DIR / "work_01_summary.csv", index=False, encoding="utf-8-sig")

print("\n[сохранено] work_01_passport.csv, work_01_missing.csv, work_01_carriers.csv,")
print("            work_01_missing_by_status.csv, work_01_summary.csv")
