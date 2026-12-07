# Orbit Cloud Platform — IAM & Access Policies

> Internal policy. Owner: Cloud Security. Defines how humans and workloads get access to Orbit Cloud Platform resources.

## 1. Principles

- **No long-lived credentials.** IAM users with access keys are forbidden; an AWS Config rule alerts within 5 minutes if one is created.
- **Least privilege.** Every role is scoped to the minimum set of actions and resources it needs.
- **Just-in-time access.** Elevated access is requested, approved, time-boxed, and logged.

## 2. Human Access

Engineers sign in through **Okta → AWS IAM Identity Center**. Permission sets:

| Permission set | dev | staging | prod | Session length |
|---|---|---|---|---|
| `ReadOnly` | ✅ | ✅ | ✅ | 8 h |
| `Developer` | ✅ | ✅ | ❌ | 8 h |
| `Operator` | ✅ | ✅ | Via JIT request | 2 h |
| `BreakGlass` | ❌ | ❌ | Via emergency request | 1 h |

Production write access requires a **just-in-time (JIT)** request in the `access-portal` with a linked ticket or incident. Requests are auto-approved for the on-call engineer of the affected service during an active SEV1/SEV2; otherwise a peer from the same team must approve.

## 3. Break-Glass Access

The `BreakGlass` role grants administrator access in `orbit-prod` and is reserved for emergencies when normal pipelines are unavailable.

1. Request via `access-portal --emergency`, citing the incident channel.
2. Two approvals are required: the Incident Commander and a member of Cloud Security.
3. All actions are recorded via CloudTrail and session recording; a Security review of the session happens within 2 business days.

## 4. Workload Identity

- Kubernetes workloads use **IAM Roles for Service Accounts (IRSA)** or EKS Pod Identity. Pods must never use the node's instance role.
- Roles are created with the `iam-service-role` Terraform module, which enforces a permissions boundary `orbit-workload-boundary`.
- Cross-account access uses role assumption with an `ExternalId` condition; resource policies granting `"Principal": "*"` are blocked by SCP.

## 5. Secrets Management

- Store secrets in **AWS Secrets Manager**; never in environment files committed to Git, ConfigMaps, or container images.
- Mount secrets with the Secrets Store CSI driver.
- Rotation every 90 days is mandatory; database credentials rotate every 30 days.
- GitHub secret scanning and `gitleaks` run on every pull request; a detected secret blocks the merge and triggers automatic rotation.

## 6. Access Reviews

- Managers review their reports' permission sets every quarter in the access portal.
- Unused permission sets (no sign-in for 60 days) are revoked automatically.
- Contractors' access expires at the end of their contract date recorded in Okta.

## 7. API Keys for Third-Party Services

Third-party API keys (for example, LLM providers or search APIs used by internal tools) are treated as secrets. Each key must have an owner, be stored in Secrets Manager, have a spending limit configured at the provider, and be rotated if a team member with access leaves.
