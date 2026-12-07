# Orbit Cloud Platform — Kubernetes Worker Nodes

> Internal reference. Owner: Compute Platform team. Covers EKS worker node pools for all Orbit clusters.

## 1. Cluster Overview

Each environment runs one shared Amazon EKS cluster per region (`ocp-staging-usw2`, `ocp-prod-usw2`, `ocp-prod-use2`). The control plane is managed by AWS; Orbit manages the **worker nodes** — the EC2 instances that actually run application pods.

The current supported Kubernetes version is **1.30**. Version 1.29 node groups must be upgraded before March 31; version 1.28 is no longer supported.

## 2. Kubernetes Worker Node System Requirements

Every worker node, regardless of pool, must meet these minimum system requirements:

| Requirement | Minimum | Notes |
|---|---|---|
| vCPU | 4 | Smaller instances waste too much capacity on DaemonSets. |
| Memory | 16 GiB | 2 GiB is reserved for kubelet and system daemons. |
| Root volume | 100 GiB gp3, encrypted | 3,000 IOPS baseline. Container image cache lives here. |
| AMI | Bottlerocket (Orbit-hardened) | Amazon Linux 2 AMIs are deprecated for new pools. |
| Architecture | `x86_64` or `arm64` (Graviton) | Graviton is preferred for cost; images must be multi-arch. |
| Network | Private subnet only | Nodes must never receive public IPs. |
| IMDS | IMDSv2 required, hop limit 1 | Blocks pods from stealing node credentials. |

Required DaemonSets on every node: `aws-node` (VPC CNI), `kube-proxy`, `ebs-csi-node`, `datadog-agent`, `falco` (runtime security), and `node-problem-detector`.

## 3. Standard Node Pools

| Pool | Instance types | Use case | Taints |
|---|---|---|---|
| `general` | m7g.xlarge, m7g.2xlarge | Default for stateless services | none |
| `compute` | c7g.2xlarge, c7g.4xlarge | CPU-bound workers, batch | `workload=compute:NoSchedule` |
| `memory` | r7g.2xlarge | Caches, JVM services with large heaps | `workload=memory:NoSchedule` |
| `gpu` | g5.xlarge, g5.2xlarge | ML inference | `nvidia.com/gpu=present:NoSchedule` |
| `system` | m7g.large | Cluster add-ons only | `CriticalAddonsOnly=true:NoSchedule` |

To land on a tainted pool, add the matching toleration **and** a `nodeSelector` for `orbit.io/pool: <pool-name>`.

## 4. Requesting a New Node Pool

1. Open a ticket in the `COMPUTE` Jira project with expected peak pod count, CPU/memory per pod, and whether you need GPUs.
2. Compute Platform adds the pool via the `eks-nodegroup` Terraform module.
3. Dedicated pools are only approved for workloads that need special hardware or strict tenant isolation; everything else should use `general`.

## 5. Autoscaling

Orbit uses **Karpenter** for node autoscaling.

- Karpenter provisions nodes within ~60 seconds when pods are `Pending` due to insufficient resources.
- Consolidation runs every 5 minutes and removes under-utilized nodes; set `karpenter.sh/do-not-disrupt: "true"` on pods that cannot tolerate eviction.
- Each pool has a hard max (`general`: 400 nodes in prod). If you hit the ceiling, pods stay `Pending`; ask Compute Platform to raise the limit.

Horizontal Pod Autoscaler (HPA) is required for every production Deployment with more than 2 replicas. Target CPU utilization is 65%.

## 6. Node Lifecycle and Patching

- Nodes are **immutable**. Never SSH into a node; SSM Session Manager access is break-glass only.
- A new Bottlerocket AMI is rolled out every two weeks. Karpenter's drift detection replaces nodes gradually, respecting PodDisruptionBudgets.
- Maximum node age is **21 days**; older nodes are forcibly recycled.
- Every production workload **must** define a PodDisruptionBudget, otherwise patching may evict all replicas at once.

## 7. Troubleshooting

| Symptom | Check |
|---|---|
| Node `NotReady` | `kubectl describe node`; look for disk pressure or CNI IP exhaustion. |
| Pods stuck `ContainerCreating` | Subnet out of IPs — VPC CNI prefix delegation must be enabled. |
| GPU pods unschedulable | Missing `nvidia.com/gpu` resource request or toleration. |
| `OOMKilled` | Memory limit too low; the `memory` pool is for heaps > 8 GiB. |
