"""Offline PostgreSQL container + filesystem snapshots for ModelForge AI."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

KEY = re.compile(r"[0-9a-f]{32,64}")
DBNAME = re.compile(r"[a-z_][a-z0-9_]{0,62}")


def checksum(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe file: {path.name}")
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def copy_new(source, dest):
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Missing or unsafe file: {source.name}")
    with source.open("rb") as inp, dest.open("xb") as out:
        shutil.copyfileobj(inp, out)
        out.flush()
        os.fsync(out.fileno())


def pg(args, *cmd, stdin=None, stdout=subprocess.PIPE):
    return subprocess.run(
        ["docker", "exec", "-i", args.container, *cmd],
        stdin=stdin if stdin is not None else subprocess.DEVNULL,
        stdout=stdout,
        check=True,
    ).stdout


def references(args):
    sql = """SELECT json_build_array(key,size,NULL) FROM versions
    UNION ALL SELECT json_build_array(artifact,NULL,checksum) FROM runs WHERE artifact IS NOT NULL"""
    rows = pg(
        args,
        "psql",
        "-XAt",
        "-v",
        "ON_ERROR_STOP=1",
        "-U",
        args.user,
        "-d",
        args.database,
        "-c",
        sql,
    )
    refs = {}
    for line in rows.splitlines():
        name, size, digest = json.loads(line)
        if not name or not KEY.fullmatch(name):
            raise ValueError("Unexpected object key")
        refs[name] = (size, digest)
    return refs


def verify_refs(args, objects, hashes):
    refs = references(args)
    if set(refs) != set(hashes):
        raise ValueError("Database reference set differs from snapshot")
    for name, (size, digest) in refs.items():
        if size is not None and (objects / name).stat().st_size != size:
            raise ValueError(f"Dataset size mismatch for {name}")
        if digest is not None and hashes[name] != digest:
            raise ValueError(f"Model checksum mismatch for {name}")


def backup(args):
    directory = args.snapshot
    if not args.objects.is_dir() or args.objects.is_symlink():
        raise ValueError("Use a real local object directory")
    refs = references(args)
    directory.mkdir(mode=0o700)
    files = directory / "objects"
    files.mkdir()
    archive = directory / "db.dump"
    with archive.open("xb") as out:
        pg(args, "pg_dump", "-Fc", "-U", args.user, "-d", args.database, stdout=out)
        os.fsync(out.fileno())
    hashes = {}
    for key in sorted(refs):
        copy_new(args.objects / key, files / key)
        hashes[key] = checksum(files / key)
    verify_refs(args, files, hashes)
    manifest = {"format": 1, "database": checksum(archive), "objects": hashes}
    with (directory / "manifest.json").open("x") as dest:
        json.dump(manifest, dest, indent=2)
        dest.flush()
        os.fsync(dest.fileno())
    print(f"Snapshot complete. {len(hashes)} referenced objects.")


def restore(args):
    if args.objects.exists() or args.objects.is_symlink():
        raise ValueError("Restore requires a new object directory")
    directory = args.snapshot
    files = directory / "objects"
    archive = directory / "db.dump"
    manifest = directory / "manifest.json"
    if directory.is_symlink() or files.is_symlink() or manifest.is_symlink():
        raise ValueError("Snapshot symlinks are not allowed")
    data = json.loads(manifest.read_bytes())
    if data["format"] != 1 or checksum(archive) != data["database"]:
        raise ValueError("Invalid or damaged snapshot")
    hashes = data["objects"]
    for key, digest in hashes.items():
        if not KEY.fullmatch(key) or checksum(files / key) != digest:
            raise ValueError("Invalid or damaged object")
    # Atomic creation guards against any pre-existing database, including an empty one.
    pg(args, "createdb", "-U", args.user, "-T", "template0", args.database)
    args.objects.mkdir(mode=0o700)
    for key, digest in hashes.items():
        copy_new(files / key, args.objects / key)
        if checksum(args.objects / key) != digest:
            raise ValueError(f"Copy verification failed: {key}")
    with archive.open("rb") as inp:
        pg(
            args,
            "pg_restore",
            "--single-transaction",
            "--no-owner",
            "--no-privileges",
            "-U",
            args.user,
            "-d",
            args.database,
            stdin=inp,
        )
    verify_refs(args, args.objects, hashes)
    print(f"Restore complete. Verified {len(hashes)} referenced objects.")


def main(operation):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--objects", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument(
        "--offline",
        action="store_true",
        required=True,
        help="Confirm all application writers and jobs are stopped",
    )
    parser.add_argument(
        "--encrypted-storage",
        action="store_true",
        required=True,
        help="Confirm source, snapshot and target storage are encrypted at rest",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.container) or not all(
        DBNAME.fullmatch(v) for v in [args.database, args.user]
    ):
        parser.error("Invalid PostgreSQL container, role or database name")
    a, b = args.snapshot.resolve(), args.objects.resolve()
    if a.is_relative_to(b) or b.is_relative_to(a):
        parser.error("Snapshot and object directories must be disjoint")
    os.umask(0o077)
    try:
        operation(args)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(
            1,
            f"Stopped: {exc}. Do not use partial output. Retry with fresh destinations.\n",
        )
