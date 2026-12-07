# Orbit Cloud Platform — Billing & Cost Allocation Policies

> Internal policy. Owner: Cloud FinOps. Applies to every team consuming Orbit Cloud Platform resources.

## 1. Purpose

Cloud spend is charged back to the team that owns each resource. This policy defines how resources must be tagged, how costs are allocated, and how budgets and alerts work.

## 2. Mandatory Cost Allocation Tags

Every taggable AWS resource **must** carry the following tags. Resources missing any tag are flagged by AWS Config rule `orbit-required-tags` and, in `orbit-dev`, deleted after 72 hours.

| Tag key | Example | Purpose |
|---|---|---|
| `orbit:cost-center` | `CC-4120` | Finance cost center that pays for the resource |
| `orbit:team` | `payments-core` | Owning engineering team |
| `orbit:service` | `ledger-api` | Service name from the service catalog |
| `orbit:environment` | `prod` | One of `dev`, `staging`, `prod` |
| `orbit:data-classification` | `confidential` | One of `public`, `internal`, `confidential`, `restricted` |

The approved Terraform modules apply these tags automatically from the `default_tags` block; you only need to supply the values.

## 3. Chargeback Model

- **Direct costs** (EC2, RDS, S3 buckets owned by a team) are charged 100% to the tagged cost center.
- **Shared Kubernetes costs** are allocated by pod resource **requests** (not usage), measured hourly by Kubecost. Over-requesting CPU therefore costs your team money even if the CPU sits idle.
- **Shared platform costs** (Transit Gateway, central logging, Network Firewall) are allocated proportionally to each team's share of direct spend, as a monthly platform fee.
- **Data transfer** between regions is charged to the team owning the source resource.

Chargeback reports are published on the 5th business day of each month in the FinOps dashboard.

## 4. Budgets and Alerts

Each team has a monthly budget agreed with Finance during quarterly planning.

| Threshold | Action |
|---|---|
| 80% of monthly budget (forecast) | Slack alert to the team channel |
| 100% of monthly budget (forecast) | Alert to the team's engineering manager and FinOps |
| 120% of monthly budget (actual) | Escalation to the director; spending freeze on new non-production resources |

Anomaly detection runs daily. A single-day spike greater than 40% above the trailing 14-day average opens a FinOps ticket automatically.

## 5. Purchasing Commitments

- Compute Savings Plans and Reserved Instances are purchased **centrally** by FinOps. Teams must not buy their own commitments.
- Target commitment coverage is 70% of steady-state compute.
- Spot instances are encouraged for stateless, interruption-tolerant workloads in the `compute` node pool.

## 6. Cost Guardrails

- GPU instances (`g5`, `p4`, `p5`) require FinOps approval when a team's monthly GPU spend would exceed $5,000.
- `orbit-dev` resources are deleted every Sunday; do not store anything you need to keep there.
- S3 buckets must have a lifecycle rule moving objects to Infrequent Access after 30 days unless data classification is `restricted`.
- NAT Gateway data processing is the most common surprise bill. Use VPC endpoints for S3, ECR, and CloudWatch Logs.

## 7. Customer Billing Data

Customer invoices are produced by the `billing-engine` service, which is subject to the quarter-end change freeze. Customer billing records are classified `restricted` and retained for 7 years per finance regulations. Never copy customer billing data into `orbit-dev` or `orbit-staging`; use the synthetic billing dataset `billing-fixtures-v3` instead.

## 8. Disputes

Teams that believe a chargeback is incorrect can file a dispute in the `FINOPS` Jira project within 30 days of the report. Include the resource ARN and the expected cost center.
