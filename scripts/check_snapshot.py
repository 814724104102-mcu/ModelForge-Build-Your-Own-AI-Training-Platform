"""Run against a fresh disposable PostgreSQL container, using synthetic data only."""

import argparse
import subprocess
from types import SimpleNamespace
from uuid import uuid4

import pytest
from snapshot import backup, checksum, pg, restore


def test_round_trip(tmp_path):
    args = SimpleNamespace(
        container=CONTAINER,
        database="snapshot_" + uuid4().hex,
        user="postgres",
        objects=tmp_path / "store",
        snapshot=tmp_path / "archive",
    )
    args.objects.mkdir()
    data = args.objects / uuid4().hex
    data.write_bytes(b"x,y\n1,2\n")
    model = args.objects / uuid4().hex
    model.write_bytes(b"synthetic artifact")
    pg(args, "createdb", "-U", "postgres", args.database)
    sql = f"""CREATE TABLE versions (key text,size integer);
    CREATE TABLE runs (artifact text,checksum text);
    INSERT INTO versions VALUES ('{data.name}',{data.stat().st_size});
    INSERT INTO runs VALUES ('{model.name}','{checksum(model)}');"""
    pg(
        args,
        "psql",
        "-v",
        "ON_ERROR_STOP=1",
        "-U",
        "postgres",
        "-d",
        args.database,
        "-c",
        sql,
    )
    backup(args)
    with pytest.raises(FileExistsError):
        backup(args)
    args.database = "restored_" + uuid4().hex
    args.objects = tmp_path / "restored"
    restore(args)
    assert (args.objects / data.name).read_bytes() == data.read_bytes()
    assert (args.objects / model.name).read_bytes() == model.read_bytes()
    args.objects = tmp_path / "other"
    with pytest.raises(subprocess.CalledProcessError):
        restore(args)
    (args.snapshot / "objects" / model.name).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        restore(args)


if __name__ == "__main__":
    from pathlib import Path
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    CONTAINER = parser.parse_args().container
    with TemporaryDirectory() as directory:
        test_round_trip(Path(directory))
    print("Verified restore, overwrite protection and corruption rejection.")
