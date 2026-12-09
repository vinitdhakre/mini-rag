# Helios Labs Incident Response Runbook

This runbook is fictional sample content written for the Mini RAG demo. It explains how engineers at Helios Labs detect, classify, communicate, and learn from production incidents.

## Purpose

An incident is any unplanned event that degrades or interrupts a customer-facing service. This runbook exists so that everyone responds the same way: quickly, calmly, and with clear ownership. It is intentionally short. If a situation is not covered, the Incident Commander decides and documents the decision afterwards.

## Severity levels

Every incident is assigned a severity as soon as there is enough information to judge impact. The severity can be raised or lowered at any time.

**SEV1 - critical.** A customer-facing outage, or a serious degradation that affects more than 25% of users. The on-call engineer must acknowledge a SEV1 page within 5 minutes. The incident channel receives an update at least every 30 minutes until the service is restored. A SEV1 also triggers a public status page notice within 15 minutes of declaration.

**SEV2 - major.** A degradation that affects between 5% and 25% of users, or a key feature that is unavailable but has a workaround. The on-call engineer must acknowledge within 15 minutes, and updates are posted at least every hour.

**SEV3 - minor.** A small or cosmetic problem, or an issue that affects a handful of users. SEV3 incidents are acknowledged by the end of the next business day and tracked as normal tickets. No status page notice is required.

When in doubt, declare the higher severity. It is easy to downgrade and costly to under-react.

## On-call rotation

Helios Labs runs a weekly on-call rotation with a primary and a secondary engineer. The handoff happens every Monday at 10:00 UTC. The outgoing engineer writes a short handoff note covering open incidents, flaky alerts, and risky deployments planned for the week. The incoming engineer confirms receipt in the on-call channel.

Engineers who were on call over a weekend and handled at least one SEV1 receive a compensatory day off, taken within the following two weeks. Nobody is scheduled for on-call in two consecutive weeks, except during staffing emergencies approved by the engineering manager.

## Escalation

If the primary on-call engineer does not acknowledge a page within the window for that severity, the system pages the secondary engineer. If the secondary also fails to acknowledge within 10 minutes, the engineering manager is paged. If nobody is reachable, the manager escalates to the Director of Engineering.

Anyone may declare an incident, including people who are not on call. If you see something that looks like a SEV1, declare it first and ask questions later.

## Roles

For SEV1 and SEV2 incidents, three roles are assigned. One person can hold a role only when the team is very small.

- **Incident Commander (IC):** owns the incident, makes decisions, and keeps the response focused. The IC does not debug; they coordinate. The first responder acts as IC until someone else takes over explicitly.
- **Communications Lead:** writes the status page updates and customer messages, and keeps internal stakeholders informed so that engineers are not interrupted.
- **Scribe:** keeps a timestamped log of actions and decisions in the incident channel. This log becomes the backbone of the postmortem.

## Communication

Each incident gets its own chat channel named `#inc-YYYYMMDD-short-name`, for example `#inc-20261104-checkout-latency`. All discussion happens in that channel so that late joiners can read the history. Voice or video bridges are allowed, but decisions made verbally must be written down by the scribe.

Customer-facing messages are factual and avoid speculation. They state what is affected, what the team is doing, and when the next update will be published. Internal jargon, blame, and guesses about the root cause are not included in public messages.

## Mitigation first

During an incident, the goal is to restore service, not to find the root cause. Typical mitigations include rolling back the last deployment, disabling a feature flag, scaling up capacity, or failing over to a standby region. Root-cause analysis begins only after customers are no longer affected. Engineers should resist the urge to apply risky fixes under pressure; a rollback that is known to work is almost always better than a clever patch.

## Post-incident review

Every SEV1 and SEV2 incident requires a blameless postmortem. The postmortem document must be published within 5 business days of resolution. It contains a timeline, the customer impact, the contributing factors, what went well, and what did not. The review focuses on systems and processes, never on individuals.

Postmortems produce action items. Each action item is a ticket with a single owner and a due date no later than 30 days after the postmortem is published. The engineering manager reviews open action items in the monthly reliability meeting, and overdue items are escalated.

## Tooling

Alerts are routed through the paging system, and dashboards for each service are linked from the on-call channel topic. The runbook for each individual service lives next to its code. Teams are expected to rehearse their most likely failure scenarios at least twice per year in a game day exercise.
