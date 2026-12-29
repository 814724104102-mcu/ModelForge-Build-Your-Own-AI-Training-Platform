"""Offline retention and local object reconciliation. Default is a read-only audit."""

import argparse
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy.orm import Session

from .database import Activity, Inference, Run, SessionToken, Version, engine


def retention(s, root, days, apply=False):
    if days < 1:
        raise ValueError("Retention must be positive")
    now = datetime.now(UTC)
    cutoff = (now - timedelta(days=days)).replace(tzinfo=None)
    queries = {
        "expired_sessions": s.query(SessionToken).filter(
            SessionToken.expires <= int(now.timestamp())
        ),
        "old_activity": s.query(Activity).filter(Activity.created < cutoff),
        "old_requests": s.query(Inference).filter(Inference.created < cutoff),
    }
    counts = {name: q.count() for name, q in queries.items()}
    stale = []
    if root is not None:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Expected a private object directory")
        expected = {key for (key,) in s.query(Version.key)} | {
            key for (key,) in s.query(Run.artifact) if key
        }
        found = set()
        for obj in root.iterdir():
            if (
                obj.is_symlink()
                or not obj.is_file()
                or not re.fullmatch(r"[0-9a-f]{32,64}", obj.name)
            ):
                continue
            found.add(obj.name)
            if (
                obj.name not in expected
                and obj.stat().st_mtime < now.timestamp() - days * 86400
            ):
                stale.append(obj)
        counts["missing_objects"] = len(expected - found)
        counts["old_orphans"] = len(stale)
        if apply and (not expected or expected - found):
            raise ValueError(
                "No references or missing objects. Check database and storage pairing."
            )
    if apply:
        for q in queries.values():
            q.delete(synchronize_session=False)
        s.commit()
        for obj in stale:
            obj.unlink()
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--days", type=int, default=int(os.getenv("RETENTION_DAYS", "90"))
    )
    parser.add_argument(
        "--apply-offline",
        action="store_true",
        help="Confirm writers are stopped, backup verified and permanently delete listed records",
    )
    parser.add_argument(
        "--local-objects",
        action="store_true",
        help="Also reconcile the configured dedicated local object directory",
    )
    args = parser.parse_args()
    if args.local_objects and os.getenv("MINIO_ENDPOINT"):
        parser.error("Use object-store lifecycle tools for MinIO")
    root = Path(os.getenv("DATA_DIR", ".storage")) if args.local_objects else None
    with Session(engine) as s:
        print(retention(s, root, args.days, args.apply_offline))


if __name__ == "__main__":
    main()
