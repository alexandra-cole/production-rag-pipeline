# Threshold Calibration Results

Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2` · Embeddings: `sentence-transformers/all-MiniLM-L6-v2` · K1=20

## Per-query top score σ(logit)

| Label | Query | Top σ |
|---|---|---|
| in-domain | How do I provision an isolated VPC in our staging environment? | 0.9999 |
| in-domain | What are the system requirements for Kubernetes worker nodes? | 0.9997 |
| in-domain | What are the mandatory cost allocation tags? | 0.9978 |
| in-domain | How do I roll back a bad production deployment? | 0.9806 |
| in-domain | Can I build an isolated VPC with network-vpc v3.9? | 0.9996 |
| in-domain | When is the holiday change freeze? | 0.9981 |
| in-domain | How do I get break-glass access in production? | 0.8483 |
| in-domain | What is the RTO and RPO for tier-1 services? | 0.9801 |
| in-domain | How are shared Kubernetes costs charged back to teams? | 0.9983 |
| in-domain | What severity level is a full outage of a customer-facing service? | 0.9945 |
| in-domain | How often are secrets rotated? | 0.9992 |
| in-domain | What are the canary deployment steps and hold times? | 0.9813 |
| in-domain | Which node pool should GPU inference workloads use? | 0.9690 |
| in-domain | How do I migrate network-vpc from v3 to v4? | 0.9996 |
| out-of-domain | What was the root cause of the major AWS us-east-1 outage announced yesterday? | 0.0116 |
| out-of-domain | Who won the most recent FIFA World Cup final? | 0.0000 |
| out-of-domain | What is the current share price of Nvidia stock? | 0.0000 |
| out-of-domain | What new features were announced at the latest Apple event? | 0.0000 |
| out-of-domain | How do I make sourdough bread at home? | 0.0000 |
| out-of-domain | What is the weather forecast for Seattle this weekend? | 0.0000 |
| out-of-domain | What are the latest changes in the EU AI Act? | 0.0000 |
| out-of-domain | Who is the current CEO of OpenAI? | 0.0000 |
| out-of-domain | What is the newest version of Kubernetes released this month? | 0.5631 |
| out-of-domain | Explain the plot of the latest Marvel movie. | 0.0000 |
| out-of-domain | What did the Federal Reserve decide at its last meeting? | 0.0000 |
| out-of-domain | Compare GCP and Azure pricing for managed Postgres today. | 0.0001 |

## Threshold sweep

| Threshold | False fallback (in-domain → web) | False internal (OOD → docs) | Weighted cost |
|---|---|---|---|
| 0.05 | 0% | 8% | 0.17 |
| 0.10 | 0% | 8% | 0.17 |
| 0.15 | 0% | 8% | 0.17 |
| 0.20 | 0% | 8% | 0.17 |
| 0.25 | 0% | 8% | 0.17 |
| 0.30 | 0% | 8% | 0.17 |
| 0.35 | 0% | 8% | 0.17 |
| 0.40 | 0% | 8% | 0.17 |
| 0.45 | 0% | 8% | 0.17 |
| 0.50 | 0% | 8% | 0.17 |
| 0.55 | 0% | 8% | 0.17 |
| 0.60 | 0% | 0% | 0.00 |
| 0.65 | 0% | 0% | 0.00 |
| 0.70 | 0% | 0% | 0.00 |
| 0.75 | 0% | 0% | 0.00 |
| 0.80 | 0% | 0% | 0.00 |
| 0.85 | 7% | 0% | 0.07 |
| 0.90 | 7% | 0% | 0.07 |
| 0.95 | 7% | 0% | 0.07 |

**Lowest in-domain score:** 0.8483 · **Highest out-of-domain score:** 0.5631

**Optimal band:** 0.60–0.80 · **Recommended threshold:** 0.70 (configured: 0.55)
