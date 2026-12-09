# Orbit Product FAQ

Orbit is a fictional developer platform used as sample content for the Mini RAG demo. This FAQ covers plans, limits, data handling, and common technical questions.

## Plans and pricing

Orbit offers three plans.

**Free.** Intended for experiments and personal projects. It includes 3 projects, 1,000 API calls per day, and 7 days of log retention. Support is community-only.

**Team.** Costs $24 per seat per month when billed monthly. It includes 50 projects, 100,000 API calls per day, and 30 days of log retention. Team customers get email support with a one-business-day response target. Annual billing gives two months free.

**Business.** Costs $79 per seat per month. It includes unlimited projects, 1,000,000 API calls per day, and 365 days of log retention. Business adds single sign-on with SAML, audit logs, and a 99.9% uptime service-level agreement. Priority support answers within four business hours.

Seats are counted by active members. Removing a member in the middle of a billing period reduces the next invoice, and the change is prorated for the remaining days when you add a seat.

## Rate limits

Besides daily quotas, each API key has a per-minute rate limit. Free keys can make 60 requests per minute, Team keys 600 requests per minute, and Business keys 3,000 requests per minute. When a limit is exceeded, the API responds with HTTP 429 and a `Retry-After` header that states how many seconds to wait. Clients should back off exponentially and respect that header.

Batch endpoints count as one request regardless of how many items they contain, up to a maximum of 500 items per batch. This makes batching the cheapest way to stay under the per-minute limit.

## API keys

API keys are created in the dashboard and shown only once. By default a key expires after 365 days, and the account owner receives an email 30 days before the expiry. Keys can be scoped to read-only or read-write, and they can be restricted to specific projects. If a key leaks, revoke it immediately; revocation takes effect within a minute across all regions. We recommend rotating keys at least once per year and never embedding them in client-side code.

## Webhooks

Orbit sends webhooks for events such as project creation, deployment completion, and quota warnings. Each request is signed with an HMAC signature in the `X-Orbit-Signature` header, and receivers should verify it. If your endpoint returns a non-2xx status or times out after 10 seconds, Orbit retries up to 5 times with exponential backoff, for a total retry window of about one hour. After the final failure the event is marked as undelivered and remains visible in the dashboard for 14 days, from where it can be replayed manually.

## Data location and backups

Customer data is stored in one of two regions: eu-central-1 or us-east-1. The region is chosen when the workspace is created and cannot be changed afterwards without a migration handled by support. Data is encrypted at rest with AES-256 and in transit with TLS 1.2 or higher.

Databases are backed up daily. Backups are retained for 35 days and are stored in the same region as the primary data. Restores are available to Business customers through self-service, while Team customers can request a restore from support. A restore from backup typically takes between 20 and 60 minutes, depending on the size of the workspace.

## Exporting and deleting data

You can export your data at any time from the dashboard in JSON or CSV format. Large exports are prepared in the background, and a download link is emailed when ready; the link stays valid for 7 days.

When an account is closed, Orbit deletes customer data within 30 days. Backups that contain the data expire according to the normal 35-day schedule, so the data is fully gone from all systems at most 65 days after closure. Customers who need immediate deletion for compliance reasons can ask support to run a manual purge.

## Availability

The Business plan includes a 99.9% monthly uptime commitment. If availability falls below that level, customers receive service credits: 10% of the monthly fee when uptime is between 99.0% and 99.9%, and 25% when it is lower than 99.0%. Planned maintenance windows are announced at least 72 hours in advance and are excluded from the calculation. Real-time status and incident history are available on the public status page.

## Troubleshooting

If requests fail with HTTP 401, check that the key is active, has the right scope, and is sent in the `Authorization` header as a bearer token. HTTP 403 means the key is valid but not allowed to access the project. HTTP 413 appears when a request body exceeds 5 MB. For intermittent timeouts, check the status page first, then try again from a different region to rule out a local network problem.
