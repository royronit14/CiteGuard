"""
CiteGuard Sample PDF Generator

Generates two realistic, multi-page PDFs using PyMuPDF (fitz):
1. acme_cloud_sla_policy.pdf (4 pages) - SLA & Security Compliance
2. nexus_api_architecture_guide.pdf (4 pages) - API Gateway Architecture

Script is idempotent and safe to re-run. Prints created file paths and page counts.
"""

import fitz  # PyMuPDF
from pathlib import Path


def create_acme_cloud_sla_policy():
    """
    Generate acme_cloud_sla_policy.pdf (4 pages).

    Contains numbered clauses, explicit SLA numbers, penalty sections
    (Standard Latency Breach vs Data Residency Breach), error codes,
    and incident escalation timelines for testing Semantic Cache trap resistance.
    """
    output_path = Path("data/sample_docs/acme_cloud_sla_policy.pdf")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()

    # Page 1: Title and Overview
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "ACME Cloud SLA & Security Compliance Policy",
        fontsize=24,
        color=(0, 0, 0),
        fontname="helv"
    )
    page.insert_text(
        (50, 100),
        "Enterprise Edition | Effective January 1, 2024",
        fontsize=12,
        color=(0.5, 0.5, 0.5)
    )
    page.insert_text(
        (50, 150),
        """
Section 1: Service Level Agreements

1.1 Standard Tier: 99.95% uptime monthly SLA, measured across all availability zones.
1.2 Mission-Critical Tier: 99.99% uptime monthly SLA with guaranteed data residency.
1.3 Uptime measurement excludes scheduled maintenance windows (max 2 hours/month).
1.4 Service credits apply only to customers maintaining current support contracts.

Section 2: Availability Definitions

2.1 Uptime refers to the percentage of time the service responds to health checks within 2 seconds.
2.2 Downtime is recorded only when ALL geographic replicas are unavailable.
2.3 Customer-side network issues do not count toward SLA downtime.
2.4 DDoS mitigations may incur temporary latency increases (notification required within 15 minutes).

Section 3: Support Escalation

3.1 Severity 1 (Complete Service Outage): Response within 15 minutes, resolution target 1 hour.
3.2 Severity 2 (Partial Degradation): Response within 1 hour, resolution target 4 hours.
3.3 Severity 3 (Minor Functionality Loss): Response within 4 hours, resolution target 24 hours.
3.4 All Severity 1 incidents trigger automatic executive escalation and 24/7 war room activation.
""",
        fontsize=11,
        color=(0, 0, 0)
    )

    # Page 2: Penalty Sections
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "Section 4: Service Level Breach Penalties",
        fontsize=18,
        color=(0, 0, 0),
        fontname="helv"
    )
    page.insert_text(
        (50, 100),
        """
Section 4.1: Standard Latency Breach Penalty

4.1.1 If Standard Tier uptime falls below 99.95% in a calendar month:
  - 95% to 99.94%: 10% service credit
  - 90% to 94.99%: 25% service credit
  - Below 90%: 50% service credit + automatic account review

4.1.2 Latency Breach Thresholds:
  - P99 latency > 500ms: 5% credit
  - P99 latency > 1000ms: 15% credit

4.1.3 Credits apply to the following month's invoice only.
4.1.4 Total monthly credit cannot exceed 50% of monthly charges.

Section 4.2: Data Residency Breach Penalty (Mission-Critical Tier Only)

4.2.1 Data residency breach occurs when customer data is replicated outside approved geographic regions.
4.2.2 Mandatory notification within 2 hours of detection.
4.2.3 Penalties:
  - Single replica outside region: 25% immediate service credit
  - Multiple replicas outside region: 100% service credit + 30-day penalty period
  - Unauthorized backup to third party: Account suspension + legal review

4.2.4 Data Residency Breach Error Codes:
  - ERR-RESIDENCY-9001: Unauthorized replication detected
  - ERR-RESIDENCY-9002: Backup checkpoint in non-approved zone
  - ERR-RESIDENCY-9003: Cross-border data transfer violation

Section 5: Incident Escalation Timelines

5.1 T+0: Automated alert to on-call engineer
5.2 T+5 minutes: Severity 1 confirmation and customer notification
5.3 T+15 minutes: Senior engineer assigned, root cause investigation begins
5.4 T+30 minutes: Executive escalation if unresolved
5.5 T+1 hour: Chief Technology Officer briefing if still active
""",
        fontsize=10,
        color=(0, 0, 0)
    )

    # Page 3: Error Codes and Authentication
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "Section 6: Error Codes & Rate Limiting",
        fontsize=18,
        color=(0, 0, 0),
        fontname="helv"
    )
    page.insert_text(
        (50, 100),
        """
Section 6.1: Critical Authentication Error Codes

ERR-AUTH-4019: Multi-factor authentication timeout
  - Description: MFA verification did not complete within 5 minutes
  - Recovery: Retry login flow or use backup authentication method
  - SLA Impact: Counts as customer-side issue, no credit

ERR-AUTH-4020: Session revocation triggered
  - Description: User session terminated due to suspicious activity
  - Recovery: Re-authenticate with fresh credentials
  - SLA Impact: No credit if triggered by customer account compromise

Section 6.2: Rate Limiting & Quota Errors

ERR-RATE-5022: Monthly quota exceeded
  - Description: Account has exceeded monthly API call limit
  - Limit: Standard Tier = 1M calls/month, Mission-Critical = 10M calls/month
  - Resolution: Upgrade tier or wait for quota reset at month boundary
  - SLA Impact: No credit (customer configuration issue)

ERR-RATE-5023: Per-minute rate limit exceeded
  - Description: Too many requests within 60-second window
  - Limit: Standard = 1000 req/min, Mission-Critical = 10000 req/min
  - Recovery: Implement exponential backoff (recommended 100ms base)
  - SLA Impact: May trigger latency credits if widespread

Section 6.3: Data Consistency Guarantees

6.3.1 All writes are replicated synchronously to primary + 1 standby (RPO = 0).
6.3.2 Read consistency: Eventual consistency within 500ms standard, < 50ms Mission-Critical.
6.3.3 Cross-region reads may see up to 3-second stale data.
6.3.4 Consistency level can be enforced per-query (applies additional latency).
""",
        fontsize=10,
        color=(0, 0, 0)
    )

    # Page 4: Compliance and Contact
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "Section 7: Compliance & Contact",
        fontsize=18,
        color=(0, 0, 0),
        fontname="helv"
    )
    page.insert_text(
        (50, 100),
        """
Section 7.1: Regulatory Compliance

7.1.1 GDPR Compliance: Personal data processed under GDPR terms; DPA required.
7.1.2 HIPAA Eligible: Available for covered entities with Business Associate Agreement.
7.1.3 SOC 2 Type II: Certified annually by third-party auditor.
7.1.4 Data Retention: Customer data retained for 30 days post-account deletion.
7.1.5 Encryption Standards: AES-256 at rest, TLS 1.3 in transit.

Section 7.2: Disaster Recovery

7.2.1 Recovery Time Objective (RTO): 1 hour for Standard Tier, 15 minutes for Mission-Critical.
7.2.2 Recovery Point Objective (RPO): Zero data loss for synchronously replicated data.
7.2.3 Backups: Maintained in geographically separate region, retained 90 days.
7.2.4 Disaster recovery drills conducted quarterly.

Section 7.3: Support Contacts

Emergency Support (24/7):
  Phone: +1-800-ACME-911 (US)
  Email: emergency@acme-cloud.com
  PagerDuty: https://acme-cloud.pagerduty.com/incidents

Technical Support:
  Portal: https://support.acme-cloud.com
  Email: support@acme-cloud.com
  Response SLA: 1 hour for Priority 1, 24 hours for Priority 3

Section 7.4: Policy Updates

This SLA is effective 2024-01-01. Updates published at https://acme-cloud.com/sla.
Customers notified 30 days in advance of material changes.
Continued use of service constitutes acceptance of current policy.

--- END OF DOCUMENT ---
""",
        fontsize=10,
        color=(0, 0, 0)
    )

    doc.save(str(output_path))
    doc.close()
    return str(output_path)


def create_nexus_api_architecture_guide():
    """
    Generate nexus_api_architecture_guide.pdf (4 pages).

    Contains API Gateway Architecture, token bucket limits, webhook retry schedules,
    mTLS certificate rotation, and cross-page references for multi-hop testing.
    """
    output_path = Path("data/sample_docs/nexus_api_architecture_guide.pdf")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()

    # Page 1: Architecture Overview
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "Nexus API Gateway: Architecture & Rate-Limiting Specification",
        fontsize=22,
        color=(0, 0, 0),
        fontname="helv"
    )
    page.insert_text(
        (50, 100),
        "Internal Technical Documentation | Version 2.3 | December 2024",
        fontsize=12,
        color=(0.5, 0.5, 0.5)
    )
    page.insert_text(
        (50, 150),
        """
1. Architecture Overview

1.1 System Design
The Nexus API Gateway is a distributed, multi-region API proxy layer designed to:
  - Provide unified interface for backend microservices
  - Enforce rate limiting and quota management
  - Handle request authentication and authorization
  - Manage webhook delivery and retry logic
  - Coordinate mutual TLS (mTLS) certificate rotation

1.2 Core Components
  - Load Balancer (L4/L7): Distributes traffic across 3 regional clusters
  - Request Router: Stateless request demultiplexing (< 5ms latency target)
  - Authentication Service: OAuth 2.0 + mTLS validation
  - Rate Limiter: Token bucket algorithm, 100us decision latency
  - Webhook Dispatcher: Async event delivery with exponential backoff (see page 3)
  - Certificate Manager: Automated mTLS rotation (see page 4)

1.3 Regional Deployment
  - US-EAST: Primary ingress point, 15Gbps capacity
  - US-WEST: Failover region, active-active load sharing
  - EU-CENTRAL: GDPR compliance zone, isolated data path

Each region contains:
  - 5 Gateway instances per zone (20 total per region)
  - Shared etcd cluster for distributed rate limit state
  - Local Redis cache (1GB) for sub-millisecond lookups
  - CloudFlare DDoS protection (Tier Enterprise)

1.4 Traffic Flow

Request arrives → Load Balancer (10us) → Identify API key & user ID (20us)
  → Rate Limit Check (100us, see Section 2) → Auth Validation (50us)
  → Route to backend (variable) → Response → Webhook trigger (async, see page 3)
  → Log & metrics (5us)

Total Nexus latency: p50 ~ 15ms, p99 ~ 50ms, p99.9 ~ 200ms
""",
        fontsize=10,
        color=(0, 0, 0)
    )

    # Page 2: Rate Limiting & Token Bucket
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "Section 2: Rate Limiting & Token Bucket Algorithm",
        fontsize=18,
        color=(0, 0, 0),
        fontname="helv"
    )
    page.insert_text(
        (50, 100),
        """
2.1 Token Bucket Implementation

The Nexus gateway uses a leaky bucket token algorithm for distributed rate limiting:

2.1.1 Per-API-Key Configuration:
  - Standard Tier: 1000 req/sec sustained, 2000 req/sec burst (10-second window)
  - Professional Tier: 5000 req/sec sustained, 10000 req/sec burst
  - Enterprise Tier: Custom limits (contact sales)

2.1.2 Token Bucket State (stored in distributed Redis cluster):
  - bucket_capacity: Maximum tokens in bucket (refill limit)
  - tokens_current: Current available tokens
  - refill_rate: Tokens added per second
  - last_refill_timestamp: Last time tokens were added

2.1.3 Refill Logic (runs every 100ms across cluster):
  time_since_last_refill = now() - last_refill_timestamp
  new_tokens = time_since_last_refill * refill_rate
  tokens_current = min(tokens_current + new_tokens, bucket_capacity)
  last_refill_timestamp = now()

2.2 Request Processing

2.2.1 On incoming request:
  IF tokens_current >= tokens_required:
    tokens_current -= tokens_required
    return "200 OK" (request proceeds)
  ELSE:
    return "429 Too Many Requests"
    X-RateLimit-Reset-After: (tokens_required - tokens_current) / refill_rate
    X-Retry-After: 1 (seconds)

2.2.2 Standard responses include headers:
  X-RateLimit-Limit: 1000
  X-RateLimit-Remaining: 847
  X-RateLimit-Reset: 1733030400 (Unix timestamp)

2.3 Burst Handling

2.3.1 Burst limit allows temporary overage (2x sustained rate):
  - Window: sliding 10-second window
  - Penalty: tokens deducted retroactively if window exceeded
  - Logging: All burst events logged for audit

2.3.2 Consecutive burst violations trigger:
  - T+0: First violation flagged (advisory only)
  - T+10 min: Second violation → 1-minute throttle (capped at 500 req/sec)
  - T+1 hour: Account review by rate-limit team

2.4 Cross-Region Consistency

2.4.1 Distributed token state maintained via:
  - Etcd for cluster membership and lock coordination
  - Redis for sub-millisecond token lookups (see page 2 for mTLS coordination)
  - Eventual consistency within 50ms (acceptable for token algorithm)

2.4.2 Failover behavior:
  - Primary region gateway fails → traffic shifted within 2 seconds
  - Token state may momentarily be inconsistent (allowable 50-token variance)
  - No customer API calls lost during failover
""",
        fontsize=10,
        color=(0, 0, 0)
    )

    # Page 3: Webhook Retry Schedule & Delivery
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "Section 3: Webhook Delivery & Retry Scheduling",
        fontsize=18,
        color=(0, 0, 0),
        fontname="helv"
    )
    page.insert_text(
        (50, 100),
        """
3.1 Webhook Event Delivery

Webhooks provide asynchronous event notifications for customer applications:

3.1.1 Supported Event Types:
  - order.created, order.updated, order.fulfilled
  - payment.succeeded, payment.failed, payment.refunded
  - user.signup, user.verified, user.deleted
  - api_key.created, api_key.rotated, api_key.revoked

3.1.2 Webhook Payload Structure:
{
  "id": "evt_xyz789",
  "type": "order.created",
  "created": 1733030000,
  "data": {...},
  "signature": "sha256=...",
  "attempt": 1
}

3.1.3 Delivery Guarantee: At-least-once (may deliver duplicates).
  Customers must implement idempotency keys to handle retries.

3.2 Retry Schedule (Exponential Backoff)

Failed webhook deliveries follow exponential backoff:

Attempt 1: Immediate (T+0 seconds)
Attempt 2: T+5 seconds (if attempt 1 fails)
Attempt 3: T+30 seconds (if attempt 2 fails)
Attempt 4: T+2 minutes (if attempt 3 fails)
Attempt 5: T+15 minutes (if attempt 4 fails)
Attempt 6: T+1 hour (if attempt 5 fails)
Attempt 7: T+4 hours (if attempt 6 fails)
Attempt 8: T+1 day (final attempt)

If all 8 attempts fail, webhook is marked as "dead" and owner notified via email.

3.3 Webhook Retry Conditions

3.3.1 Retry triggered on:
  - HTTP status >= 400 (any error)
  - Network timeout (> 30 seconds)
  - DNS resolution failure
  - SSL/TLS handshake failure (see page 4 for mTLS renewal timeline)

3.3.2 No retry on:
  - 2xx responses (success)
  - 410 Gone (customer endpoint disabled)
  - After 8 total attempts

3.4 Webhook Verification

3.4.1 Customers verify webhook authenticity using HMAC-SHA256:
  signature = HMAC-SHA256(webhook_secret, event_id + "|" + timestamp + "|" + body)

3.4.2 Webhook secret management:
  - Provided during endpoint registration
  - Can be rotated by customer (old secret valid for 24 hours during rotation)
  - Nexus stores hash only (never plaintext)

3.5 Dead Letter Queue (DLQ)

3.5.1 Events failing all 8 attempts are stored in DLQ for 30 days.
3.5.2 Customers can query DLQ via /webhooks/dlq API (see reference to rate limits on page 2).
3.5.3 Manual replay available via /webhooks/{id}/replay endpoint.
""",
        fontsize=10,
        color=(0, 0, 0)
    )

    # Page 4: mTLS Certificate Rotation & Cross-References
    page = doc.new_page()
    page.insert_text(
        (50, 50),
        "Section 4: mTLS Certificate Rotation & Security",
        fontsize=18,
        color=(0, 0, 0),
        fontname="helv"
    )
    page.insert_text(
        (50, 100),
        """
4.1 Mutual TLS (mTLS) Overview

4.1.1 mTLS enforced on all inter-gateway communication:
  - Gateway-to-gateway connections use mTLS
  - Gateway-to-backend service connections use mTLS
  - Certificate-based authentication for webhook retry endpoints (see page 3)

4.1.2 Certificate Infrastructure:
  - Root CA: Private, offline, signed by Nexus Security team
  - Intermediate CA: Online, managed by HashiCorp Vault
  - Leaf Certificates: Per-gateway, auto-rotated every 90 days

4.2 Certificate Rotation Timeline

Automatic rotation window:
  - T-30 days: Certificate valid but marked "rotate_soon"
  - T-14 days: New certificate generated and signed by Intermediate CA
  - T-7 days: New certificate deployed to 10% of gateways (canary)
  - T-3 days: New certificate deployed to remaining 90% (rolling, 5% per hour)
  - T+0: Old certificate expires (monitored for stragglers)
  - T+7 days: Old certificate revoked in OCSP responder

4.2.1 Rotation Failure Mitigation:
  - If rotation fails on a gateway, automated alerts trigger within 10 minutes
  - Failing gateway marked unhealthy, removed from load balancer
  - On-call engineer receives PagerDuty alert
  - Automatic rollback to previous certificate if rotation incomplete

4.3 Certificate Pinning (Webhook Endpoints)

4.3.1 For Enterprise customers, certificate pinning available:
  - Customer submits Nexus gateway certificates for approval
  - Webhook retries (from page 3) only succeed if mTLS cert matches pin
  - Pinned certificate list updated at gateway refresh (every 1 hour)

4.3.2 Pin update latency:
  - Customer updates pin via /webhooks/certificate-pins API
  - Change propagates within 60 seconds to all 60 regional gateway instances
  - During propagation, both old and new pins accepted (graceful transition)

4.4 Cross-References & Related Documentation

4.4.1 For rate limiting details, see Section 2 (token bucket implementation).
4.4.2 For webhook retry behavior with TLS errors, see Section 3.3.1.
4.4.3 For authentication error codes (mTLS failures), see ACME Cloud SLA document, Section 6.1.
4.4.4 For cross-region consistency during mTLS rollout, see Section 1.4 (Traffic Flow).

4.5 Compliance & Audit

4.5.1 All certificate operations logged to centralized audit system.
4.5.2 Certificate inventory exported monthly in SIEM format.
4.5.3 mTLS configuration validated by quarterly security audit.
4.5.4 Any certificate compromise detected → immediate revocation + customer notification.

--- END OF TECHNICAL DOCUMENTATION ---

Document prepared by: Infrastructure & Security Team
Last updated: 2024-12-15
Next scheduled review: 2025-03-15
""",
        fontsize=10,
        color=(0, 0, 0)
    )

    doc.save(str(output_path))
    doc.close()
    return str(output_path)


def main():
    """Generate both PDFs and report results."""
    print("Generating CiteGuard sample PDFs...")
    print()

    # Generate ACME Cloud SLA Policy
    path1 = create_acme_cloud_sla_policy()
    doc1 = fitz.open(path1)
    text1_sample = "".join([page.get_text() for page in doc1])[:100]
    page_count1 = len(doc1)
    doc1.close()
    print(f"[OK] Created: {path1}")
    print(f"  Pages: {page_count1}")
    print(f"  Sample text: {text1_sample}...")
    print()

    # Generate Nexus API Architecture Guide
    path2 = create_nexus_api_architecture_guide()
    doc2 = fitz.open(path2)
    text2_sample = "".join([page.get_text() for page in doc2])[:100]
    page_count2 = len(doc2)
    doc2.close()
    print(f"[OK] Created: {path2}")
    print(f"  Pages: {page_count2}")
    print(f"  Sample text: {text2_sample}...")
    print()

    print("All PDFs generated successfully!")
    return path1, path2


if __name__ == "__main__":
    main()
