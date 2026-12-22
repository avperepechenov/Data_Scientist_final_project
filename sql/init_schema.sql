-- Схема таблиц Olist E-Commerce для PostgreSQL
-- Также используется для хранения результатов анализа и метаданных ML-моделей (этап 5)

CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(64) PRIMARY KEY,
    customer_unique_id VARCHAR(64) NOT NULL,
    customer_zip_code_prefix INTEGER,
    customer_city VARCHAR(120),
    customer_state CHAR(2)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id VARCHAR(64) PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL REFERENCES customers(customer_id),
    order_status VARCHAR(32),
    order_purchase_timestamp TIMESTAMP,
    order_approved_at TIMESTAMP,
    order_delivered_carrier_date TIMESTAMP,
    order_delivered_customer_date TIMESTAMP,
    order_estimated_delivery_date TIMESTAMP
);

CREATE TABLE IF NOT EXISTS products (
    product_id VARCHAR(64) PRIMARY KEY,
    product_category_name VARCHAR(120),
    product_name_lenght INTEGER,
    product_description_lenght INTEGER,
    product_photos_qty INTEGER,
    product_weight_g DOUBLE PRECISION,
    product_length_cm DOUBLE PRECISION,
    product_height_cm DOUBLE PRECISION,
    product_width_cm DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS category_translation (
    product_category_name VARCHAR(120) PRIMARY KEY,
    product_category_name_english VARCHAR(120)
);

CREATE TABLE IF NOT EXISTS sellers (
    seller_id VARCHAR(64) PRIMARY KEY,
    seller_zip_code_prefix INTEGER,
    seller_city VARCHAR(120),
    seller_state CHAR(2)
);

CREATE TABLE IF NOT EXISTS order_items (
    order_id VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    order_item_id INTEGER NOT NULL,
    product_id VARCHAR(64) NOT NULL REFERENCES products(product_id),
    seller_id VARCHAR(64) NOT NULL REFERENCES sellers(seller_id),
    shipping_limit_date TIMESTAMP,
    price DOUBLE PRECISION,
    freight_value DOUBLE PRECISION,
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE IF NOT EXISTS order_payments (
    order_id VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    payment_sequential INTEGER NOT NULL,
    payment_type VARCHAR(32),
    payment_installments INTEGER,
    payment_value DOUBLE PRECISION,
    PRIMARY KEY (order_id, payment_sequential)
);

-- Отзывы покупателей. Ограничений намеренно нет: таблица справочная, и одна
-- строка с пустым order_id не должна валить заливку всего датасета.
CREATE TABLE IF NOT EXISTS reviews (
    review_id VARCHAR(64),
    order_id VARCHAR(64),
    review_score INTEGER,
    review_comment_title TEXT,
    review_comment_message TEXT,
    review_creation_date TIMESTAMP,
    review_answer_timestamp TIMESTAMP
);

-- Геолокация по почтовым индексам. Пайплайн ее не заливает (нет в OLIST_FILES),
-- таблица описана для полноты датасета.
CREATE TABLE IF NOT EXISTS geolocation (
    geolocation_zip_code_prefix INTEGER,
    geolocation_lat DOUBLE PRECISION,
    geolocation_lng DOUBLE PRECISION,
    geolocation_city VARCHAR(120),
    geolocation_state CHAR(2)
);

-- Результаты запусков пайплайна: пишет src/db_exporter.save_analysis_run.
-- Набор колонок должен совпадать с тем, что пишет код, иначе INSERT падает
-- с ошибкой "column ... does not exist".
CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id SERIAL PRIMARY KEY,
    run_timestamp TEXT NOT NULL,
    rows_processed INTEGER NOT NULL,
    total_revenue_brl DOUBLE PRECISION,
    avg_order_brl DOUBLE PRECISION,
    peak_date TEXT,
    peak_revenue_brl DOUBLE PRECISION,
    anomalous_days_count INTEGER,
    metrics_json TEXT
);

-- Реестр обученных моделей и их метрик: пишет src/db_exporter.save_models_registry
CREATE TABLE IF NOT EXISTS ml_models_registry (
    saved_at TEXT NOT NULL,
    task TEXT NOT NULL,
    model_name TEXT NOT NULL,
    target_col TEXT NOT NULL,
    model_path TEXT,
    metrics_json TEXT,
    feature_importance_json TEXT
);

-- BI-витрины для REST API: обновляет src/db_exporter.save_summary_tables_to_db
CREATE TABLE IF NOT EXISTS daily_revenue_summary (
    date TEXT,
    daily_revenue_brl DOUBLE PRECISION,
    trend_brl DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS states_revenue_summary (
    customer_state TEXT,
    orders_count INTEGER,
    total_revenue_brl DOUBLE PRECISION,
    avg_check_brl DOUBLE PRECISION
);
