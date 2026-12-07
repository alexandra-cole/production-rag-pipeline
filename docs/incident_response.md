# Orbit Cloud Platform — Incident Response Process

> Internal process. Owner: Site Reliability Engineering (SRE). Applies to every production-impacting event.

## 1. Severity Levels

| Severity | Definition | Response target | Who is paged |
|---|---|---|---|
| **SEV1** | Full outage of a customer-facing service, data loss, or security breach | Acknowledge in 5 min | Service on-call + SRE Incident Commander + Engineering leadership |
| **SEV2** | Major degradation (error rate > 5% or p99 latency > 3× SLO) for a subset of customers | Acknowledge in 15 min | Service on-call + SRE Incident Commander |
| **SEV3** | Minor degradation, workaround available | Next business hour | Service on-call |
| **SEV4** | Cosmetic issue or internal tooling problem | Next sprint | Ticket only |

When in doubt, declare the higher severity. Downgrading later is free; under-reacting is not.

## 2. Declaring an Incident

1. Type `/incident declare` in Slack. The incident bot creates a channel `#inc-<date>-<short-name>`, a Zoom bridge, and an incident ticket.
2. Assign roles: **Incident Commander (IC)**, **Communications Lead**, and **Operations Lead**. One person may hold several roles in a SEV3.
3. Post an initial status within 15 minutes using the status template.

## 3. Roles

- **Incident Commander** — owns decisions and coordination. Does not debug.
- **Operations Lead** — drives technical mitigation; delegates investigation threads.
- **Communications Lead** — posts updates to `#status-internal` every 30 minutes (SEV1) or 60 minutes (SEV2) and drafts the external status page message for Customer Support approval.

## 4. Mitigation First

The first priority is stopping customer impact, not finding the root cause. Preferred mitigations, in order:

1. Roll back the most recent deploy (see Deployment Runbook §4).
2. Disable the feature flag associated with the change.
3. Fail over traffic to `us-east-2` using `orbit region failover --service <name> --to use2`.
4. Scale out the affected service.
5. Shed load by enabling rate limits at the API gateway.

## 5. Customer Communication

- The Communications Lead drafts the external status page update; Customer Support approves the wording before it is published.
- SEV1 incidents require a status page update within 30 minutes of declaration and every hour until resolved.
- Enterprise customers with a named Technical Account Manager receive a direct email in addition to the status page.
- After resolution, a customer-facing incident summary is published within 3 business days for every SEV1.

## 6. Postmortems

- A blameless postmortem is **required** for every SEV1 and SEV2, due within 5 business days.
- Postmortems use the template in Confluence and must include: timeline, customer impact, root cause, contributing factors, what went well, and action items with owners and due dates.
- Action items are tracked in Jira with the `postmortem` label; SEV1 action items have a 30-day SLA.
- Postmortems are reviewed in the weekly Reliability Review meeting on Wednesdays.

## 7. On-Call Expectations

- On-call rotations are one week long, handing off Mondays at 10:00 Pacific.
- Primary on-call must be able to reach a laptop within 15 minutes.
- On-call engineers receive a stipend and a recovery day after any week with an overnight page.
- Every alert must have a linked runbook; alerts without runbooks are deleted after 30 days.
