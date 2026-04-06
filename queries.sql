-- ============================================================
--  Real Estate Market Analysis — SQL Queries
--  Author  : Raksha Gowda
--  GitHub  : github.com/rakshagowda291125-droid
-- ============================================================


-- ──────────────────────────────────────────────────────────────
-- TABLE STRUCTURE (SQLite / PostgreSQL compatible)
-- ──────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS real_estate (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    location     TEXT    NOT NULL,
    sqft         INTEGER NOT NULL,
    bedrooms     INTEGER NOT NULL,
    bathrooms    INTEGER NOT NULL,
    age_years    REAL,
    floor        INTEGER,
    parking      INTEGER DEFAULT 0,
    furnished    TEXT    CHECK(furnished IN ('Unfurnished','Semi-Furnished','Furnished')),
    price_sqft   REAL    NOT NULL,
    total_price  REAL    NOT NULL  -- in Lakhs (INR)
);


-- ──────────────────────────────────────────────────────────────
-- 1. DATA QUALITY CHECKS
-- ──────────────────────────────────────────────────────────────

-- Check for NULLs in critical columns
SELECT
    SUM(CASE WHEN price_sqft IS NULL  THEN 1 ELSE 0 END) AS null_price_sqft,
    SUM(CASE WHEN sqft       IS NULL  THEN 1 ELSE 0 END) AS null_sqft,
    SUM(CASE WHEN location   IS NULL  THEN 1 ELSE 0 END) AS null_location,
    SUM(CASE WHEN age_years  IS NULL  THEN 1 ELSE 0 END) AS null_age
FROM real_estate;

-- Detect price outliers using IQR method
WITH stats AS (
    SELECT
        PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY price_sqft) AS q1,
        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY price_sqft) AS q3
    FROM real_estate
),
iqr AS (
    SELECT q1, q3, (q3 - q1) AS iqr_val FROM stats
)
SELECT
    id, location, price_sqft,
    ROUND(q1 - 1.5 * iqr_val, 2) AS lower_fence,
    ROUND(q3 + 1.5 * iqr_val, 2) AS upper_fence,
    CASE
        WHEN price_sqft < (q1 - 1.5 * iqr_val) THEN 'OUTLIER_LOW'
        WHEN price_sqft > (q3 + 1.5 * iqr_val) THEN 'OUTLIER_HIGH'
        ELSE 'OK'
    END AS outlier_flag
FROM real_estate, iqr
WHERE outlier_flag != 'OK'
ORDER BY price_sqft DESC;


-- ──────────────────────────────────────────────────────────────
-- 2. LOCATION ANALYSIS
-- ──────────────────────────────────────────────────────────────

-- Median price, listing count, and premium vs cheapest area
WITH location_stats AS (
    SELECT
        location,
        ROUND(AVG(price_sqft), 0)    AS avg_price_sqft,
        ROUND(AVG(total_price), 2)   AS avg_total_price,
        COUNT(*)                     AS listing_count,
        ROUND(MIN(price_sqft), 0)    AS min_price,
        ROUND(MAX(price_sqft), 0)    AS max_price,
        ROUND(STDDEV(price_sqft), 0) AS price_stddev
    FROM real_estate
    GROUP BY location
),
cheapest AS (
    SELECT MIN(avg_price_sqft) AS base_price FROM location_stats
)
SELECT
    ls.*,
    ROUND((ls.avg_price_sqft - c.base_price) / c.base_price * 100, 1) AS pct_premium_vs_cheapest,
    RANK() OVER (ORDER BY ls.avg_price_sqft DESC) AS price_rank
FROM location_stats ls, cheapest c
ORDER BY avg_price_sqft DESC;


-- ──────────────────────────────────────────────────────────────
-- 3. DEMAND INDEX CALCULATION
-- ──────────────────────────────────────────────────────────────

-- Composite demand score: 60% price weight + 40% volume weight
WITH base AS (
    SELECT
        location,
        ROUND(AVG(price_sqft), 2) AS avg_price,
        COUNT(*)                  AS volume
    FROM real_estate
    GROUP BY location
),
maxvals AS (
    SELECT MAX(avg_price) AS max_price, MAX(volume) AS max_volume FROM base
)
SELECT
    b.location,
    b.avg_price,
    b.volume,
    ROUND(
        (b.avg_price / m.max_price) * 0.60 +
        (b.volume    / m.max_volume) * 0.40,
    3) AS demand_index,
    CASE
        WHEN ((b.avg_price/m.max_price)*0.60 + (b.volume/m.max_volume)*0.40) >= 0.85 THEN 'HIGH'
        WHEN ((b.avg_price/m.max_price)*0.60 + (b.volume/m.max_volume)*0.40) >= 0.65 THEN 'MODERATE'
        ELSE 'LOW'
    END AS demand_tier
FROM base b, maxvals m
ORDER BY demand_index DESC;


-- ──────────────────────────────────────────────────────────────
-- 4. PRICE DRIVERS ANALYSIS
-- ──────────────────────────────────────────────────────────────

-- Average price by BHK configuration
SELECT
    bedrooms        AS bhk,
    COUNT(*)        AS listing_count,
    ROUND(AVG(sqft), 0)        AS avg_sqft,
    ROUND(AVG(price_sqft), 0)  AS avg_price_sqft,
    ROUND(AVG(total_price), 2) AS avg_total_price_lakhs,
    ROUND(MIN(total_price), 2) AS min_price_lakhs,
    ROUND(MAX(total_price), 2) AS max_price_lakhs
FROM real_estate
GROUP BY bedrooms
ORDER BY bedrooms;

-- Furnished premium analysis
SELECT
    furnished,
    COUNT(*)                    AS count,
    ROUND(AVG(price_sqft), 0)  AS avg_price_sqft,
    ROUND(
        (AVG(price_sqft) - MIN(AVG(price_sqft)) OVER()) /
         MIN(AVG(price_sqft)) OVER() * 100
    , 1) AS pct_premium_vs_unfurnished
FROM real_estate
GROUP BY furnished
ORDER BY avg_price_sqft;

-- Price by floor (grouped into ranges)
SELECT
    CASE
        WHEN floor = 0     THEN 'Ground'
        WHEN floor BETWEEN 1 AND 5  THEN 'Low (1–5)'
        WHEN floor BETWEEN 6 AND 10 THEN 'Mid (6–10)'
        WHEN floor BETWEEN 11 AND 20 THEN 'High (11–20)'
        ELSE 'Penthouse (21+)'
    END AS floor_range,
    COUNT(*)                   AS listings,
    ROUND(AVG(price_sqft), 0)  AS avg_price_sqft
FROM real_estate
GROUP BY floor_range
ORDER BY avg_price_sqft DESC;

-- Age impact on price (decile buckets)
SELECT
    NTILE(5) OVER (ORDER BY age_years) AS age_quintile,
    ROUND(MIN(age_years), 1)   AS age_min,
    ROUND(MAX(age_years), 1)   AS age_max,
    COUNT(*)                   AS count,
    ROUND(AVG(price_sqft), 0)  AS avg_price_sqft
FROM real_estate
GROUP BY age_quintile
ORDER BY age_quintile;


-- ──────────────────────────────────────────────────────────────
-- 5. PRICE SEGMENTATION
-- ──────────────────────────────────────────────────────────────

-- Budget segment distribution
SELECT
    CASE
        WHEN total_price < 30           THEN 'Budget (<₹30L)'
        WHEN total_price BETWEEN 30 AND 75  THEN 'Affordable (₹30–75L)'
        WHEN total_price BETWEEN 75 AND 150 THEN 'Mid-range (₹75–150L)'
        WHEN total_price BETWEEN 150 AND 300 THEN 'Premium (₹150–300L)'
        ELSE 'Luxury (>₹300L)'
    END AS segment,
    COUNT(*)                   AS listings,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 1) AS pct_share,
    ROUND(AVG(price_sqft), 0)  AS avg_price_sqft,
    GROUP_CONCAT(DISTINCT location) AS top_locations
FROM real_estate
GROUP BY segment
ORDER BY MIN(total_price);


-- ──────────────────────────────────────────────────────────────
-- 6. CROSS-ANALYSIS: LOCATION × FURNISHED
-- ──────────────────────────────────────────────────────────────

SELECT
    location,
    ROUND(AVG(CASE WHEN furnished='Unfurnished'    THEN price_sqft END), 0) AS unfurnished_avg,
    ROUND(AVG(CASE WHEN furnished='Semi-Furnished' THEN price_sqft END), 0) AS semi_furnished_avg,
    ROUND(AVG(CASE WHEN furnished='Furnished'      THEN price_sqft END), 0) AS furnished_avg,
    ROUND(
        (AVG(CASE WHEN furnished='Furnished' THEN price_sqft END) -
         AVG(CASE WHEN furnished='Unfurnished' THEN price_sqft END)) /
         AVG(CASE WHEN furnished='Unfurnished' THEN price_sqft END) * 100
    , 1) AS furnished_premium_pct
FROM real_estate
GROUP BY location
ORDER BY furnished_premium_pct DESC;


-- ──────────────────────────────────────────────────────────────
-- 7. SUMMARY VIEW (for Power BI / reporting)
-- ──────────────────────────────────────────────────────────────

CREATE OR REPLACE VIEW vw_market_summary AS
SELECT
    location,
    bedrooms,
    furnished,
    COUNT(*)                     AS listings,
    ROUND(AVG(sqft), 0)          AS avg_sqft,
    ROUND(AVG(price_sqft), 0)    AS avg_price_sqft,
    ROUND(MEDIAN(price_sqft), 0) AS median_price_sqft,
    ROUND(AVG(total_price), 2)   AS avg_total_price,
    ROUND(STDDEV(price_sqft), 0) AS price_volatility
FROM real_estate
GROUP BY location, bedrooms, furnished;
