# Orbit Cloud Platform — Core Architecture

> Internal reference. Owner: Platform Architecture Guild. Applies to all workloads running on the Orbit Cloud Platform (OCP).

## 1. Platform Overview

Orbit Cloud Platform (OCP) is our internal infrastructure layer built on top of AWS. Product teams never create raw AWS resources by hand; every network, cluster, database, and IAM role is provisioned through the approved Terraform modules in the `orbit-infra-modules` registry and deployed by the `infra-pipeline` CI system.

OCP runs in two primary AWS regions:

| Region | Role | Notes |
|---|---|---|
| `us-west-2` (Oregon) | Primary | All production traffic is served here by default. |
| `us-east-2` (Ohio) | Secondary / DR | Warm standby; receives replicated data and 10% canary traffic. |

All new services must be deployable to both regions from day one; single-region designs are rejected at architecture review.

## 2. Account Structure

Every environment lives in its own AWS account under the `orbit-org` AWS Organization:

- `orbit-dev` — sandbox experimentation, auto-nuked every Sunday at 02:00 UTC.
- `orbit-staging` — pre-production; mirrors production topology at reduced scale.
- `orbit-prod` — production; changes only via the deployment pipeline.
- `orbit-shared-services` — Transit Gateway, central logging, container registry (ECR), and the Terraform state bucket.
- `orbit-security` — GuardDuty aggregation, CloudTrail organization trail, Security Hub.

Service Control Policies (SCPs) on the organization block the creation of internet gateways in any account except `orbit-shared-services` and block disabling CloudTrail anywhere.

## 3. Network Topology

All VPCs connect through a hub-and-spoke Transit Gateway (TGW) hosted in `orbit-shared-services`. Egress to the internet is centralized through the egress VPC, which runs AWS Network Firewall with a domain allow-list.

### 3.1 CIDR Allocation

| Environment | Supernet | Per-VPC size |
|---|---|---|
| dev | `10.10.0.0/16` | `/22` |
| staging | `10.20.0.0/16` | `/21` |
| prod | `10.30.0.0/15` | `/20` |

CIDRs are allocated by the IPAM pool `orbit-ipam`; never hard-code a CIDR block in Terraform.

### 3.2 Standard VPC Layout

A standard VPC has three subnet tiers across three Availability Zones:

1. **Public tier** — only load balancers. No compute.
2. **Private tier** — application workloads (EKS nodes, ECS tasks). Egress routes to the TGW.
3. **Data tier** — RDS, ElastiCache, OpenSearch. No route to the TGW egress path at all.

## 4. Isolated VPCs

An **isolated VPC** is a VPC with **no route to the internet and no attachment to the shared egress path**. Isolated VPCs are used for PCI workloads, load tests that must not touch shared services, and security research.

### 4.1 How to provision an isolated VPC in the staging environment

1. Open a request in the `#platform-network` channel using the *Isolated VPC* template and get approval from a Platform Network engineer.
2. In your team's infra repository, add a module block using `network-vpc` **v4.2 or later**:

```hcl
module "isolated_vpc" {
  source            = "orbit-registry/network-vpc/aws"
  version           = "~> 4.2"
  environment       = "staging"
  name              = "payments-isolated"
  isolation_mode    = "full"          # no IGW, no NAT, no TGW egress
  ipam_pool         = "orbit-ipam-staging"
  enable_vpc_endpoints = ["s3", "ecr.api", "ecr.dkr", "logs", "sts"]
}
```

3. Run `make plan ENV=staging` and attach the plan output to your pull request.
4. After merge, `infra-pipeline` applies the change to the `orbit-staging` account. Isolated VPCs in staging require **one approval**; in production they require **two approvals including the Security on-call**.
5. Verify isolation with `orbit-netcheck --vpc payments-isolated --expect-no-egress`. The check must report `EGRESS: BLOCKED` before you deploy workloads.

Because isolated VPCs have no egress, workloads must pull images from ECR through the VPC endpoints listed above. Package installs from the public internet (pip, npm, apt) will fail by design; bake dependencies into images.

## 5. Shared Services

| Service | Location | Purpose |
|---|---|---|
| ECR | shared-services, `us-west-2` | Container images; replicated to `us-east-2`. |
| Central logging | shared-services | CloudWatch Logs → Kinesis → OpenSearch, 30-day hot retention. |
| Terraform state | shared-services | S3 bucket `orbit-tf-state` with DynamoDB locking table `orbit-tf-locks`. |
| Secrets | each account | AWS Secrets Manager; rotation every 90 days is mandatory. |

## 6. Design Principles

- **Everything as code.** Console changes are detected by AWS Config drift rules and reverted within 24 hours.
- **Least privilege.** See the IAM & Access Policies document.
- **Cell-based isolation.** Large services shard tenants into cells of at most 500 tenants each so a single bad deploy cannot take down every customer.
- **Regional independence.** A service must be able to serve from `us-east-2` alone within the 30-minute Recovery Time Objective (RTO). Recovery Point Objective (RPO) is 5 minutes for tier-1 data stores.
