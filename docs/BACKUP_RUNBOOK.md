# CiteGuard Operational Runbook: Backup, Durability & Disaster Recovery

## Overview
This runbook defines the operational procedures for creating, verifying, restoring, and maintaining backups of CiteGuard production data (`/app/data`), including identity databases (`auth.db`), tenant-isolated uploads, FAISS vector indexes, BM25 JSON corpuses, and semantic cache SQLite databases.

CiteGuard utilizes a coordinated backup engine (`app/ops/backup.py`) featuring:
- SQLite online backup API (`sqlite3.Connection.backup()`) with `PRAGMA integrity_check`.
- SHA-256 streaming file checksums and inventory manifests (`manifest.json`).
- Atomic staging and directory publication (`os.replace()`).
- Tenant isolation preservation.

---

## 1. Backup Architecture & Storage

- **Data Root:** `/app/data` inside the API container is backed by the Docker volume `citeguard_data`.
- **Backup Destination:** Host-backed directory mounted at `/backups` inside the container, configured via `.env`:
  ```env
  BACKUP_HOST_DIR=./data/backups
  ```
- **Durability Guarantee:** Host bind mounting ensures backups survive container recreation, removal, or image updates. Operators must copy backups off-host (e.g., to encrypted S3, cloud object storage, or separate physical backup hardware) for disaster recovery protection against host disk failure.

---

## 2. Maintenance-Window Backup Procedure

Because SQLite online backup and file copying require a stable dataset, run backups during a scheduled maintenance window or low-traffic period following these steps:

1. **Notify Users & Drain Ingress:**
   Place the application in maintenance mode or stop incoming frontend requests before stopping the API.

2. **Stop API & Drain Background Tasks:**
   Ensure all active requests and background tasks have finished execution:
   ```powershell
   docker compose stop api
   ```

3. **Execute Backup via One-Off Container:**
   Run the backup CLI command against the persistent volume using the host-backed `/backups` mount:
   ```powershell
   docker compose run --rm api python -m app.ops.backup create /backups
   ```
   *Note: The CLI outputs the path of the created backup directory (e.g., `/backups/backup_20261215_120000_a1b2c3d4`).*

4. **Verify Completed Backup:**
   Immediately verify the newly created backup integrity (checksums, file sizes, manifest, and SQLite integrity):
   ```powershell
   docker compose run --rm api python -m app.ops.backup verify /backups/backup_20261215_120000_a1b2c3d4
   ```
   *(Expected output: `Verification result: True`)*

5. **Restart Services:**
   Restore normal operations by bringing the API and UI back up:
   ```powershell
   docker compose up -d
   ```

6. **Validate Health & Readiness:**
   Verify API readiness and UI reachability:
   ```powershell
   Invoke-RestMethod -Uri "http://localhost:8000/readyz"
   ```

---

## 3. Off-Host Export & Retention

- Backups are stored locally in the host directory specified by `BACKUP_HOST_DIR` (default: `./data/backups`).
- **Off-Host Replication:** Regularly sync local backups to immutable, encrypted cloud storage (e.g., AWS S3 with Object Lock or GCP Cloud Storage):
  ```powershell
  # Example AWS S3 sync (run from host)
  aws s3 sync ./data/backups s3://your-secure-citeguard-backups-bucket/backups/ --sse aws:kms
  ```
- **Retention Policy:** Retain hourly backups for 24 hours, daily backups for 30 days, and monthly backups for 1 year. Never delete the last known-good backup.

---

## 4. Disaster Recovery & Restoration Procedure

**CRITICAL SAFETY RULE:** Never perform a recovery test or restore directly against the active production data volume (`citeguard_data`) without first backing up current state and verifying the backup in an isolated environment.

### Step-by-Step Restoration (Isolated or Staged Recovery):

1. **Stop All Services:**
   ```powershell
   docker compose down
   ```

2. **Verify the Target Backup:**
   Ensure the backup is intact and passes verification:
   ```powershell
   docker compose run --rm api python -m app.ops.backup verify /backups/<backup_id>
   ```

3. **Restore into Target Data Root:**
   The target data root must be empty or non-existent. To restore into `/app/data` (resetting the live volume):
   *Caution: This will overwrite existing data in `/app/data`. Ensure live data is backed up first if needed.*
   ```powershell
   docker compose run --rm api python -m app.ops.backup restore /backups/<backup_id> /app/data
   ```

4. **Verify Permissions & Ownership:**
   Ensure files within `/app/data` have correct permissions for the runtime user:
   ```powershell
   docker compose run --rm api python -c "from pathlib import Path; print(list(Path('/app/data').iterdir()))"
   ```

5. **Start Services and Validate:**
   ```powershell
   docker compose up -d
   Invoke-RestMethod -Uri "http://localhost:8000/readyz"
   ```

---

## 5. Security & Compliance

- **Permissions:** Backup files contain sensitive tenant documents, embeddings, and authentication password hashes. Ensure host permissions on `BACKUP_HOST_DIR` restrict access strictly to authorized administrators (e.g., `chmod 700` on Linux/macOS or restricted ACLs on Windows).
- **Git Exclusion:** `data/backups/` and `backups/` are strictly excluded via `.gitignore` to prevent accidental credential or data leakage into version control.
- **Confidentiality:** Backups are unencrypted at rest by default on the local filesystem. Operators must ensure disk-level encryption (e.g., BitLocker on Windows, LUKS on Linux) or encrypted storage volumes are utilized.
