-- Основной аналитический SQL-запрос (совместим с PostgreSQL и SQLite)
-- Объединяет заказы, покупателей, позиции, платежи, товары и переводы категорий

WITH payment_agg AS (
    SELECT
        order_id,
        SUM(payment_value) AS total_payment_value,
        MAX(payment_installments) AS max_installments,
        MIN(payment_type) AS primary_payment_type
    FROM order_payments
    GROUP BY order_id
),
item_agg AS (
    SELECT
        oi.order_id,
        COUNT(*) AS items_count,
        SUM(oi.price) AS items_price_total,
        SUM(oi.freight_value) AS freight_total,
        AVG(p.product_weight_g) AS avg_product_weight_g,
        MIN(COALESCE(ct.product_category_name_english, p.product_category_name, 'unknown')) AS main_category
    FROM order_items oi
    LEFT JOIN products p ON oi.product_id = p.product_id
    LEFT JOIN category_translation ct ON p.product_category_name = ct.product_category_name
    GROUP BY oi.order_id
)
SELECT
    o.order_id,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    c.customer_unique_id,
    c.customer_city,
    c.customer_state,
    ia.items_count,
    ia.items_price_total,
    ia.freight_total,
    ia.avg_product_weight_g,
    ia.main_category,
    pa.total_payment_value,
    pa.max_installments,
    pa.primary_payment_type
FROM orders o
INNER JOIN customers c ON o.customer_id = c.customer_id
LEFT JOIN item_agg ia ON o.order_id = ia.order_id
LEFT JOIN payment_agg pa ON o.order_id = pa.order_id
WHERE o.order_status IS NOT NULL;
