# Orbit Cloud Platform — Terraform Module Registry

> Internal reference. Owner: Platform Infrastructure. Describes the approved modules in `orbit-infra-modules` and their supported versions.

## 1. How the Registry Works

All infrastructure is built from versioned modules in the private registry `orbit-registry`. Teams pin modules with a pessimistic constraint (`~> 4.2`) so they receive patch releases automatically but never a breaking major version.

Module releases follow semantic versioning:

- **Major** (4.0.0): breaking input or state changes; migration guide required.
- **Minor** (4.2.0): new features, backward compatible.
- **Patch** (4.2.3): bug fixes only.

## 2. Supported Module Versions

| Module | Current | Previous (still supported) | End of support for previous |
|---|---|---|---|
| `network-vpc` | 4.2.x | 3.9.x | June 30 |
| `eks-nodegroup` | 2.6.x | 2.4.x | April 30 |
| `rds-postgres` | 5.1.x | 4.8.x | May 31 |
| `s3-bucket` | 3.3.x | 3.1.x | already ended |
| `iam-service-role` | 1.7.x | 1.5.x | March 31 |

The **previous** versions are what most teams were on until last month's platform upgrade. They still receive security patches until the end-of-support date but no new features.

## 3. `network-vpc` — Version Differences

`network-vpc` v4.0 was a major release. The older **v3.x** modules (v3.8 and v3.9, used by most teams until last month) differ in important ways:

| Capability | v3.x (older) | v4.2+ (current) |
|---|---|---|
| Standard 3-tier VPC | ✅ | ✅ |
| IPAM-based CIDR allocation | ❌ (manual `cidr_block`) | ✅ (`ipam_pool`) |
| **Isolated VPC** (`isolation_mode = "full"`) | ❌ **Not supported** | ✅ |
| Partial isolation (no NAT, TGW still attached) | ✅ via `enable_nat = false` | ✅ via `isolation_mode = "egress-only-tgw"` |
| VPC endpoints list | Only `s3` and `dynamodb` gateway endpoints | Any interface endpoint |
| Network Firewall integration | ❌ | ✅ |

**Can you provision an isolated VPC with the older v3.x modules?** No. The v3.x `network-vpc` module always creates a Transit Gateway attachment with a default route to the shared egress VPC, so the result is never truly isolated. Setting `enable_nat = false` on v3.x only removes the NAT gateway; traffic can still leave through the TGW. To build an isolated VPC you must upgrade to `network-vpc` v4.2 or later.

### 3.1 Migrating from v3.x to v4.x

1. Bump the version constraint to `~> 4.2`.
2. Replace `cidr_block = "..."` with `ipam_pool = "orbit-ipam-<env>"`. Use `existing_cidr` to keep an already-allocated range and avoid replacement.
3. Run the provided state migration: `orbit tf migrate network-vpc --from 3 --to 4`. This performs the required `terraform state mv` operations for renamed subnet resources.
4. Run `make plan` and confirm **zero destroys** on subnets and route tables before merging.

## 4. `eks-nodegroup`

- v2.6 adds Karpenter `NodePool` support and Bottlerocket as default AMI.
- v2.4 (previous) still uses Cluster Autoscaler and Amazon Linux 2. New pools must use v2.6.

## 5. `rds-postgres`

- v5.1 enforces `storage_encrypted = true` and IAM database authentication.
- v4.8 (previous) allows password auth; teams must migrate before May 31.
- Both versions create automated backups with 14-day retention; production requires `deletion_protection = true`.

## 6. Module Usage Rules

- Never fork a registry module into your repository. Open a PR against `orbit-infra-modules` instead.
- Never use `terraform apply` from a laptop against staging or production; only `infra-pipeline` holds apply credentials.
- Remote state lives in `s3://orbit-tf-state/<account>/<team>/<stack>.tfstate` with DynamoDB locking.
- Run `orbit tf lint` before opening a PR; it checks for unpinned module versions and hard-coded CIDRs.
