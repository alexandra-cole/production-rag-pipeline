# Orbit Cloud Platform — Deployment Runbook

> Internal runbook. Owner: Release Engineering. Use this document for every production and staging deployment.

## 1. Deployment Pipeline Overview

All application deployments flow through **Orbit Deploy**, our Argo CD–based GitOps pipeline:

1. A merge to `main` builds a container image in GitHub Actions and pushes it to ECR with an immutable tag (`<service>:<git-sha>`).
2. The pipeline opens an automated pull request against the `orbit-gitops` repository that bumps the image tag for **staging**.
3. After staging soak (minimum 30 minutes with no SLO burn alerts), a release captain promotes the same image to **production**.

Never build a separate image for production. The exact image digest that passed staging is the one that ships.

## 2. Pre-Deployment Checklist

Before promoting to production, confirm:

- [ ] Staging deploy has soaked ≥ 30 minutes and the `slo-burn-rate` dashboard is green.
- [ ] Database migrations are **backward compatible** (expand → migrate → contract). No column drops in the same release as code that stops using them.
- [ ] Feature flags for risky changes default to **off** in LaunchControl.
- [ ] The change is not inside a **change freeze** window (see §6).
- [ ] The on-call engineer for the service has acknowledged the deploy in `#deploys`.

## 3. Progressive Delivery Strategy

Production uses **canary deployments** managed by Argo Rollouts:

| Step | Traffic to new version | Hold time | Automatic analysis |
|---|---|---|---|
| 1 | 5% | 10 min | Error rate < 1%, p99 latency < 1.2× baseline |
| 2 | 25% | 10 min | Same as above |
| 3 | 50% | 15 min | Same as above + saturation < 80% |
| 4 | 100% | — | — |

If any analysis step fails, Argo Rollouts aborts and shifts 100% of traffic back to the stable ReplicaSet automatically.

Stateful services that cannot run two versions side by side use **blue/green** instead, with a manual promotion gate.

## 4. Rollback Procedure

Rollbacks are always preferred over roll-forward fixes during an incident.

1. Run `orbit deploy rollback --service <name> --env prod`. This reverts the GitOps commit and Argo CD syncs the previous image within ~2 minutes.
2. If the GitOps repository is unavailable, use the emergency path: `kubectl argo rollouts undo <rollout-name> -n <namespace>` with the break-glass role (see IAM & Access Policies).
3. Database migrations are **not** rolled back automatically. If a migration must be reverted, page the Database on-call; never run a down-migration by hand in production.
4. Post a message in `#deploys` with the reason and open an incident ticket if customers were impacted.

## 5. Infrastructure Deployments (Terraform)

Infrastructure changes go through `infra-pipeline`, not Orbit Deploy:

- `make plan ENV=<env>` runs locally against read-only credentials and produces a plan file.
- Pull requests must include the plan output. Reviewers check for unexpected `destroy` actions.
- Plans that destroy a stateful resource (RDS, S3 bucket, EBS volume) are blocked unless the PR carries the `allow-destroy` label applied by a Platform lead.
- Applies to `orbit-prod` run only between 09:00 and 16:00 Pacific, Monday–Thursday.

## 6. Change Freeze Windows

| Window | Dates | Scope |
|---|---|---|
| Holiday freeze | Dec 18 – Jan 3 | All production changes |
| Quarter-end billing close | Last 2 business days of each quarter | Billing and payments services |
| Major customer events | Announced in `#release-calendar` | Named services only |

Exceptions require approval from the VP of Engineering and are logged in the `freeze-exceptions` register.

## 7. Post-Deployment Verification

- Watch the service's golden-signals dashboard (latency, traffic, errors, saturation) for 15 minutes after reaching 100%.
- Run the synthetic smoke suite: `orbit smoke --service <name> --env prod`.
- Confirm the deployment marker appears in Datadog so on-call can correlate future alerts.

## 8. Common Failure Modes

| Symptom | Likely cause | Action |
|---|---|---|
| `ImagePullBackOff` | Image tag not replicated to the target region's ECR | Wait for replication (≤ 5 min) or re-run the replication job |
| Canary aborts at 5% | Real regression, or noisy baseline | Check analysis run details before retrying; never skip analysis |
| `OutOfSync` stuck in Argo CD | Manual `kubectl edit` drift | Revert the manual change; all changes go through Git |
| Pods `Pending` | Node pool at max capacity | See Kubernetes Worker Nodes guide, §5 Autoscaling |
