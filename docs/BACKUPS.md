# Offline backups and recovery

These utilities support PostgreSQL in Docker and a dedicated local filesystem object directory. Use separately managed snapshots for MinIO and MLflow. Rehearse recovery before accepting production data.

## Preconditions

Use a protected operator machine and encrypted disks at source, backup and destination. The utilities do not encrypt files. The flags acknowledge operator checks. Treat database dumps and fitted pipelines as sensitive executable content. Only restore your own authenticated snapshots. SHA-256 checks detect accidental damage but cannot authenticate a malicious replacement.

Stop the web app, API, Celery scheduler, workers and any external writers. Leave the source database running. Verify that no active jobs or pending object writes remain. For Compose the default object path is /store inside the API container. Use a read-only mount or docker cp from the stopped API container to a new private directory on encrypted storage. For host installations use the configured DATA_DIR. Check the database and storage refer to the same installation.

## Create and restore

Run from the repository root with Python 3.12. The example assumes postgres is the database user. Substitute actual container and storage paths.

```sh
python3 scripts/backup.py --offline --encrypted-storage --container forge-db-1 --database postgres --objects /secure/objects --snapshot /secure/backups/run-001
python3 scripts/restore.py --offline --encrypted-storage --container restore-db-1 --database recovered_forge --objects /secure/recovered --snapshot /secure/backups/run-001
```

Use a new snapshot directory every time. Restore creates a new database and object directory, checks archive and object hashes and confirms referenced sizes and checksums. It refuses existing targets. On any error quarantine partial outputs and retry with fresh names. Do not start serving until references are verified. Point a private test API at the new database and object path, run Alembic migrations, verify a download and a known prediction, then authorize the cutover. Keep the old installation offline for rollback. Revoke restored sessions and rotate deployment credentials before allowing traffic. The database contains historical authentication state.

For an independent rehearsal using synthetic data, run `uv run python scripts/check_snapshot.py --container NAME` against a **disposable** PostgreSQL container. The check creates two test databases and deliberately exercises overwrite refusal and checksum rejection. Destroy the disposable instance after the drill.

## Retention

Run `uv run python -m backend.maintenance --days 90` for a read-only count of expired sessions, older request records and activity. Optional `--local-objects` includes unreferenced, old, hex-named files from the dedicated local object root. This option must only be used when the database owns the entire directory. Apply only after stopping writers and verifying a backup by adding `--apply-offline`. Deletion is permanent and changes historical counts, drift windows and labeled performance. The command does not remove projects, dataset versions, model runs, shared access or external artifacts. Set a retention interval consistent with your own legal and operational requirements.

