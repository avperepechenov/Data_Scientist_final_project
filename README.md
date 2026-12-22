# Автоматизация обработки данных (Olist E-Commerce Pipeline)

Итоговый проект программы **«Data Scientist»** Академии Синергия: модульный Python-пайплайн, который автоматически загружает данные маркетплейса из разных источников, проверяет их качество, очищает, проводит статистический и временной анализ, обучает базовые ML-модели, формирует визуальные отчеты (PDF, Excel, HTML) и сохраняет результаты в БД с REST API для BI-систем.

## Датасет

Используется открытый набор данных [**Brazilian E-Commerce Public Dataset by Olist**](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (\~99,4 тыс. заказов за 2016–2018 годы в 9 связанных CSV-таблицах).

В репозитории лежит готовый сэмпл `data/raw/sample/`: 1000 заказов и связанные с ними покупатели, позиции, платежи, товары и продавцы. С ним проект запускается сразу после клонирования, без Kaggle: `python download_data.py --sample` раскладывает сэмпл в `data/raw/`, откуда его читает пайплайн.

Полный датасет качается скриптом `download_data.py` (нужен бесплатный аккаунт Kaggle и токен `kaggle.json`, инструкция в шапке скрипта). Сэмпл из полного датасета собирает `make_sample.py`: он берёт 1000 заказов и оставляет в остальных таблицах только связанные с ними строки, иначе JOIN в `sql/queries.sql` не находит связей.

## Структура проекта

```text
Data_Scientist_final_project/
├── data/
│   ├── raw/                  # Исходные CSV Olist + products_catalog.xlsx
│   │   └── sample/           # Сэмпл на 1000 заказов, чтобы запускать без Kaggle
│   └── processed/            # Очищенная витрина olist_cleaned.csv
├── src/
│   ├── config.py             # Пути, параметры PostgreSQL/SQLite и API из .env
│   ├── logger.py             # Единое логирование в консоль и logs/pipeline.log
│   ├── loader.py             # Загрузка: CSV, Excel, SQL (JOIN), REST API
│   ├── validator.py          # Проверка дубликатов, пропусков, типов и выбросов (IQR/Z-score)
│   ├── cleaner.py            # Очистка, кодирование (One-Hot/Label), масштабирование, даты
│   ├── analyzer.py           # Статистики, декомпозиция временных рядов, аномалии, ML
│   ├── reporter.py           # Matplotlib, Seaborn, Plotly, PDF (ReportLab), Excel, SMTP
│   ├── db_exporter.py        # Сохранение запусков, моделей и BI-витрин в БД
│   └── api_server.py         # REST API (FastAPI) для интеграции с BI
├── sql/
│   ├── init_schema.sql       # DDL-схема таблиц для PostgreSQL и SQLite
│   └── queries.sql           # Аналитический запрос с CTE, JOIN и агрегатами
├── scripts/
│   ├── run_pipeline.py       # Единая точка входа для всего пайплайна
│   └── schedule_cron.txt     # Примеры расписания для cron и Task Scheduler
├── notebooks/
│   └── demo_colab.ipynb      # Демонстрационный ноутбук для Google Colab
├── tests/
│   ├── test_loader.py        # Тесты загрузки и валидации
│   ├── test_cleaner.py       # Тесты очистки и кодирования
│   └── test_analyzer.py      # Тесты статистик, временных рядов и ML
├── reports/                  # Сгенерированные PDF, Excel, PNG и Plotly HTML
├── models/                   # Сохраненные ML-модели (.joblib)
├── download_data.py          # Скачивание датасета с Kaggle или раскладка сэмпла
├── make_sample.py            # Сборка сэмпла из полного датасета
├── .env.example
├── .gitignore
└── requirements.txt
```

## Быстрый старт

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Создание локального файла настроек (по умолчанию SQLite и SMTP_DRY_RUN=true)
cp .env.example .env      # Windows PowerShell: copy .env.example .env

# 3. Данные: сэмпл из репозитория, Kaggle не нужен
python download_data.py --sample
#    Полный датасет вместо сэмпла: python download_data.py (нужен kaggle.json)

# 4. Полный запуск пайплайна (этапы 1 -> 5)
python -m scripts.run_pipeline
```

После запуска появятся:

* `data/processed/olist_cleaned.csv` — очищенная и подготовленная таблица;
* `models/freight_regressor.joblib` и `models/delay_classifier.joblib` — обученные ML-модели;
* `reports/olist_report.pdf`, `reports/olist_report.xlsx`, `reports/revenue_interactive.html`, `reports/\*.png` — отчеты и визуализации;
* `logs/pipeline.log` — подробный лог всех шагов.

## Переключение на PostgreSQL и реальный SMTP

В файле `.env`:

* для PostgreSQL укажите `DB_BACKEND=postgresql` и заполните `PG_HOST`, `PG_PORT`, `PG_DATABASE`, `PG_USER`, `PG_PASSWORD`, затем примените `sql/init_schema.sql`;
* для отправки email укажите `SMTP_DRY_RUN=false`, `SMTP_USER`, `SMTP_PASSWORD` и `SMTP_RECEIVER`.

## REST API для BI-систем

```bash
uvicorn src.api_server:app --reload --port 8000
```

Интерактивная документация Swagger: `http://127.0.0.1:8000/docs`.
Основные эндпоинты:

* `GET /health` — проверка доступности;
* `GET /metrics/latest` — метрики последнего запуска;
* `GET /models` — реестр ML-моделей и их метрик;
* `GET /states/top?limit=10` — топ штатов по выручке;
* `GET /revenue/daily?limit=90` — дневная выручка и тренд.

## Автозапуск по расписанию

Готовые команды для Linux `cron` и Windows `Task Scheduler` находятся в файле `scripts/schedule_cron.txt`.

## Юнит-тесты

```bash
pytest -v
```

## Ключевые результаты на реальных данных Olist

*Цифры ниже получены на полном датасете (99,4 тыс. заказов). На сэмпле из `data/raw/sample/` они будут другими: в нём 1000 заказов.*

* Обработано заказов: **99 441** (выявлено и заполнено пропусков в 10 колонках, обработаны выбросы методом IQR `clip`).
* Пиковый день продаж: **2017-11-24** (**151 796.75 BRL**, Черная пятница); декомпозиция временного ряда по Z-score остатков выявила 4 аномальных дня (21–24 ноября 2017).
* **Регрессия (`RandomForestRegressor`, прогноз стоимости доставки):** `RMSE = 5.06`, `MAE = 3.54`, `R² = 0.705`.
* **Классификация (`RandomForestClassifier`, прогноз задержки доставки):** `ROC-AUC = 0.758`, `accuracy = 0.780`, `recall = 0.592`, `precision = 0.204`, `F1 = 0.303` (обучена строго на реально доставленных заказах с `class_weight="balanced"`).
* ***Примечание:*** Классификатор задержек обучен на сильно несбалансированном классе: опозданий около 8% от доставленных заказов. При пороге 0,5 модель почти не предсказывает положительный класс, поэтому *precision* и *recall* на сэмпле близки к нулю, а опорной метрикой служит ROC-AUC (0,61 на сэмпле, 0,76 на полном датасете).

## Возможные улучшения

Представляется, что текущая версия полностью закрывает требования проекта, однако для дальнейшего развития в портфолио можно добавить:

* **Новые бизнес-признаки в `sql/queries.sql`:** совпадение штата продавца и покупателя (расстояние доставки), время подтверждения оплаты (`order_approved_at - order_purchase_timestamp`) и объём посылки (длина × ширина × высота).
* **Настройка порога и бустинг:** подбор порога вероятности для `RandomForestClassifier` (баланс `precision`/`recall`) и сравнение с `HistGradientBoostingClassifier` / `LightGBM`.
* **Адаптер входной схемы:** маппинг колонок для подключения любого другого маркетплейса без изменения модулей `cleaner.py`, `analyzer.py` и `reporter.py`.
* **Полноценный PostgreSQL + Docker:** запуск БД и FastAPI через `docker-compose.yml`.
