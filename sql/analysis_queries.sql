-- Tourism Experience Analytics: business questions answered in SQL
-- Each block starts with "-- name:" so the Streamlit app can list and run it.

-- name: Travellers and visits by continent
SELECT c.Continent,
       COUNT(DISTINCT v.UserId)           AS travellers,
       COUNT(*)                           AS visits,
       ROUND(AVG(v.Rating), 2)            AS avg_rating
FROM visit v
JOIN traveller t ON t.UserId = v.UserId
JOIN continent c ON c.ContinentId = t.ContinentId
GROUP BY c.Continent
ORDER BY visits DESC;

-- name: Top 10 source countries
SELECT co.Country,
       COUNT(*)                AS visits,
       ROUND(AVG(v.Rating), 2) AS avg_rating
FROM visit v
JOIN traveller t ON t.UserId = v.UserId
JOIN country co  ON co.CountryId = t.CountryId
WHERE co.Country <> 'Unknown'
GROUP BY co.Country
ORDER BY visits DESC
LIMIT 10;

-- name: Most popular attractions with ratings
SELECT a.Attraction,
       ty.AttractionType,
       COUNT(*)                AS visits,
       ROUND(AVG(v.Rating), 2) AS avg_rating
FROM visit v
JOIN attraction a       ON a.AttractionId = v.AttractionId
JOIN attraction_type ty ON ty.AttractionTypeId = a.AttractionTypeId
GROUP BY a.Attraction, ty.AttractionType
ORDER BY visits DESC
LIMIT 15;

-- name: Attraction types ranked by satisfaction
SELECT ty.AttractionType,
       COUNT(*)                                             AS visits,
       ROUND(AVG(v.Rating), 2)                              AS avg_rating,
       ROUND(100.0 * SUM(v.Rating >= 4) / COUNT(*), 1)      AS pct_happy
FROM visit v
JOIN attraction a       ON a.AttractionId = v.AttractionId
JOIN attraction_type ty ON ty.AttractionTypeId = a.AttractionTypeId
GROUP BY ty.AttractionType
ORDER BY avg_rating DESC;

-- name: Visit mode mix by continent (%)
SELECT c.Continent,
       ROUND(100.0 * SUM(m.VisitMode = 'Business') / COUNT(*), 1) AS business_pct,
       ROUND(100.0 * SUM(m.VisitMode = 'Couples')  / COUNT(*), 1) AS couples_pct,
       ROUND(100.0 * SUM(m.VisitMode = 'Family')   / COUNT(*), 1) AS family_pct,
       ROUND(100.0 * SUM(m.VisitMode = 'Friends')  / COUNT(*), 1) AS friends_pct,
       ROUND(100.0 * SUM(m.VisitMode = 'Solo')     / COUNT(*), 1) AS solo_pct
FROM visit v
JOIN traveller t  ON t.UserId = v.UserId
JOIN continent c  ON c.ContinentId = t.ContinentId
JOIN visit_mode m ON m.VisitModeId = v.VisitModeId
GROUP BY c.Continent
ORDER BY COUNT(*) DESC;

-- name: Monthly seasonality
SELECT v.VisitMonth            AS month,
       COUNT(*)                AS visits,
       ROUND(AVG(v.Rating), 2) AS avg_rating
FROM visit v
GROUP BY v.VisitMonth
ORDER BY v.VisitMonth;

-- name: Yearly trend with year-on-year change
WITH yearly AS (
    SELECT VisitYear, COUNT(*) AS visits, ROUND(AVG(Rating), 2) AS avg_rating
    FROM visit
    GROUP BY VisitYear
)
SELECT VisitYear,
       visits,
       avg_rating,
       ROUND(100.0 * (visits - LAG(visits) OVER (ORDER BY VisitYear))
             / LAG(visits) OVER (ORDER BY VisitYear), 1) AS yoy_change_pct
FROM yearly
ORDER BY VisitYear;

-- name: Lowest-rated attractions (min 50 visits)
SELECT a.Attraction,
       COUNT(*)                                        AS visits,
       ROUND(AVG(v.Rating), 2)                         AS avg_rating,
       ROUND(100.0 * SUM(v.Rating <= 2) / COUNT(*), 1) AS pct_unhappy
FROM visit v
JOIN attraction a ON a.AttractionId = v.AttractionId
GROUP BY a.Attraction
HAVING COUNT(*) >= 50
ORDER BY avg_rating ASC
LIMIT 10;

-- name: Best attraction for each visit mode
WITH ranked AS (
    SELECT m.VisitMode,
           a.Attraction,
           COUNT(*)                AS visits,
           ROUND(AVG(v.Rating), 2) AS avg_rating,
           ROW_NUMBER() OVER (PARTITION BY m.VisitMode
                              ORDER BY AVG(v.Rating) DESC, COUNT(*) DESC) AS rn
    FROM visit v
    JOIN attraction a ON a.AttractionId = v.AttractionId
    JOIN visit_mode m ON m.VisitModeId = v.VisitModeId
    GROUP BY m.VisitMode, a.Attraction
    HAVING COUNT(*) >= 30
)
SELECT VisitMode, Attraction, visits, avg_rating
FROM ranked
WHERE rn = 1
ORDER BY VisitMode;

-- name: Repeat vs one-time travellers
WITH per_user AS (
    SELECT UserId, COUNT(*) AS trips, AVG(Rating) AS avg_rating
    FROM visit
    GROUP BY UserId
)
SELECT CASE WHEN trips = 1 THEN 'One-time' WHEN trips <= 3 THEN '2-3 visits' ELSE '4+ visits' END AS traveller_group,
       COUNT(*)                     AS travellers,
       ROUND(AVG(avg_rating), 2)    AS avg_rating
FROM per_user
GROUP BY traveller_group
ORDER BY MIN(trips);

-- name: Regions sending the happiest travellers (min 200 visits)
SELECT r.Region,
       COUNT(*)                AS visits,
       ROUND(AVG(v.Rating), 2) AS avg_rating
FROM visit v
JOIN traveller t ON t.UserId = v.UserId
JOIN region r    ON r.RegionId = t.RegionId
GROUP BY r.Region
HAVING COUNT(*) >= 200
ORDER BY avg_rating DESC;
