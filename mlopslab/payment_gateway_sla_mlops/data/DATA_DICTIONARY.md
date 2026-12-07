# Data dictionary

| Column | Meaning | Range |
|---|---|---|
| record_id | Identifier only; never a model input | Unique string |
| requests_per_second | Incoming payment requests per second | Integer 50–2000 |
| cpu_utilization | CPU utilization percentage | 10–100 |
| pending_requests | Queued requests | Integer 0–1500 |
| upstream_latency | Upstream response latency in ms | 50–900 |
| retry_rate | Retry rate percentage | 0–35 |
| active_instances | Active service instances | Integer 2–20 |
| cache_hit_rate | Cache hit percentage | 10–95 |
| promotion_active | Flash sale/promotion indicator | 0 or 1 |
| sla_breach | Generated binary target | 0 or 1 |

V1: 800 rows, seed 42. V2: 400 rows, seed 43. V2 changes normalized draws a, c, d and e to U(0.25, 1); other normalized inputs remain U(0, 1), and promotion is Bernoulli(0.5).
