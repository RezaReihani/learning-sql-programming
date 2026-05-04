/*
  Analyze Most Demanded Products Online
  Dataset: 1000 customers choosing between 'shirt' and 'hat'
*/

-- ============================================================
-- 1. OVERALL PRODUCT DEMAND
-- ============================================================
-- Hats lead with 570 orders (57%), shirts at 430 (43%).
-- Resolution: hats are the most demanded product overall.
SELECT
    shirt_or_hat                              AS product,
    COUNT(*)                                  AS total_orders,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM people), 1) AS pct
FROM people
GROUP BY shirt_or_hat
ORDER BY total_orders DESC;

-- ============================================================
-- 2. DEMAND BY STATE (top 10)
-- ============================================================
-- California, Texas, and Florida drive the highest volume.
SELECT
    p.state,
    s.state_name,
    p.shirt_or_hat                            AS product,
    COUNT(*)                                  AS orders
FROM people p
JOIN states s ON p.state = s.state_abbrev
GROUP BY p.state, p.shirt_or_hat
ORDER BY orders DESC
LIMIT 10;

-- ============================================================
-- 3. DEMAND BY REGION
-- ============================================================
-- South has the highest absolute demand; hat leads in every region.
SELECT
    s.region,
    p.shirt_or_hat                            AS product,
    COUNT(*)                                  AS orders,
    ROUND(COUNT(*) * 100.0 /
          SUM(COUNT(*)) OVER (PARTITION BY s.region), 1) AS pct_within_region
FROM people p
JOIN states s ON p.state = s.state_abbrev
GROUP BY s.region, p.shirt_or_hat
ORDER BY s.region, orders DESC;

-- ============================================================
-- 4. DEMAND BY TEAM
-- ============================================================
-- All three teams (blue, green, red) prefer hats over shirts.
-- Green team has the highest hat demand.
SELECT
    team,
    shirt_or_hat                              AS product,
    COUNT(*)                                  AS orders,
    ROUND(COUNT(*) * 100.0 /
          SUM(COUNT(*)) OVER (PARTITION BY team), 1) AS pct_within_team
FROM people
GROUP BY team, shirt_or_hat
ORDER BY team, orders DESC;

-- ============================================================
-- 5. HIGH-VALUE CUSTOMERS BY PRODUCT PREFERENCE
-- ============================================================
-- Average quiz points as a proxy for customer engagement level.
SELECT
    shirt_or_hat                              AS product,
    COUNT(*)                                  AS customers,
    ROUND(AVG(CAST(quiz_points AS FLOAT)), 1) AS avg_quiz_points,
    MAX(CAST(quiz_points AS INT))             AS max_quiz_points,
    MIN(CAST(quiz_points AS INT))             AS min_quiz_points
FROM people
GROUP BY shirt_or_hat;

-- ============================================================
-- 6. DEMAND GAP ANALYSIS BY STATE
--    (states where shirt demand most lags behind hat demand)
-- ============================================================
-- Identifies where to focus shirt marketing to close the gap.
SELECT
    p.state,
    s.state_name,
    SUM(CASE WHEN p.shirt_or_hat = 'hat'   THEN 1 ELSE 0 END) AS hat_orders,
    SUM(CASE WHEN p.shirt_or_hat = 'shirt' THEN 1 ELSE 0 END) AS shirt_orders,
    SUM(CASE WHEN p.shirt_or_hat = 'hat'   THEN 1 ELSE 0 END) -
    SUM(CASE WHEN p.shirt_or_hat = 'shirt' THEN 1 ELSE 0 END) AS gap
FROM people p
JOIN states s ON p.state = s.state_abbrev
GROUP BY p.state
ORDER BY gap DESC
LIMIT 10;

-- ============================================================
-- 7. SUGGESTED IMPROVEMENTS
-- ============================================================
/*
  Current limitations & how to improve:

  a) Add a product_category table to support more than two products
     and enable richer demand tracking as the catalog grows.

  b) Add an order_date column to people (or a separate orders table)
     so demand can be tracked over time (monthly/quarterly trends).

  c) Add a price/revenue column to measure demand by revenue, not
     just order count, giving a truer picture of business value.

  d) Create a VIEW for reusable demand summaries:
*/

CREATE VIEW IF NOT EXISTS vw_product_demand_by_region AS
SELECT
    s.region,
    p.shirt_or_hat                            AS product,
    COUNT(*)                                  AS orders
FROM people p
JOIN states s ON p.state = s.state_abbrev
GROUP BY s.region, p.shirt_or_hat;

/*
  e) Index shirt_or_hat and state for faster GROUP BY / WHERE filtering
     on large datasets:
*/

CREATE INDEX IF NOT EXISTS idx_people_product ON people(shirt_or_hat);
CREATE INDEX IF NOT EXISTS idx_people_state   ON people(state);
