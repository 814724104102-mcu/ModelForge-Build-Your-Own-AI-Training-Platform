"""Decode untrusted uploads outside the API/worker. No pickle or executable IPC."""

import csv
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import BoundedSemaphore
from zipfile import ZipFile

MAX_BYTES = 10 * 1024**2
MAX_CELLS = 3_000_000
MAX_EXPANDED = 50_000_000
MAX_RESULT = 64 * 1024**2
SLOTS = BoundedSemaphore(2)


def _headers(columns):
    if (
        not 1 <= len(columns) <= 500
        or len(set(columns)) != len(columns)
        or any(
            not c.strip() or len(c) > 256 or any(ord(ch) < 32 for ch in c)
            for c in columns
        )
    ):
        raise ValueError("Invalid headers")


def _unique(pairs):
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("Duplicate JSON property")
    return mapping


def _decode(blob, suffix):
    import pandas as pd

    stream = io.BytesIO(blob)
    if suffix == ".xlsx":
        with ZipFile(stream) as archive:
            parts = archive.infolist()
            if (
                len(parts) > 2048
                or len({p.filename for p in parts}) != len(parts)
                or sum(p.file_size for p in parts) > MAX_EXPANDED
                or any(
                    p.flag_bits & 1 or p.filename.lower().endswith(".bin")
                    for p in parts
                )
            ):
                raise ValueError("Invalid workbook")
            for p in parts:
                if p.filename.endswith((".xml", ".rels")):
                    xml = archive.read(p).replace(b"\x00", b"").upper()
                    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
                        raise ValueError("DTD forbidden")
        stream.seek(0)
        frame = pd.read_excel(stream, engine="openpyxl", header=None)
        raw = frame.iloc[0]
        if raw.isna().any():
            raise ValueError("Missing column names")
        _headers(list(map(str, raw)))
        frame = frame.iloc[1:].reset_index(drop=True).infer_objects()
        frame.columns = raw.tolist()
    elif suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(
            stream,
            thrift_string_size_limit=2**20,
            thrift_container_size_limit=100000,
            arrow_extensions_enabled=False,
        )
        m = pf.metadata
        if (
            m.num_columns > 500
            or m.num_rows * m.num_columns > MAX_CELLS
            or m.num_row_groups > 4096
            or sum(m.row_group(i).total_byte_size for i in range(m.num_row_groups))
            > MAX_EXPANDED
        ):
            raise ValueError("Parquet dimensions exceeded")
        frame = pf.read(use_threads=False).to_pandas(use_threads=False)
    elif suffix == ".csv":
        if b"\x00" in blob:
            raise ValueError("Invalid text")
        rows = csv.reader(
            io.StringIO(blob.decode("utf-8-sig"), newline=""), strict=True
        )
        columns = next(rows)
        _headers(columns)
        for n, row in enumerate(rows, 1):
            if n * len(columns) > MAX_CELLS or (row and len(row) != len(columns)):
                raise ValueError("Malformed CSV")
        frame = pd.read_csv(stream)
    elif suffix == ".json":
        json.loads(blob, object_pairs_hook=_unique)
        frame = pd.read_json(stream)
    else:
        raise ValueError("Unknown file type")
    if (
        frame.empty
        or frame.size > MAX_CELLS
        or frame.memory_usage(deep=True).sum() > MAX_RESULT
    ):
        raise ValueError("Table too large")
    frame.columns = frame.columns.map(str)
    _headers(frame.columns)
    for col in frame:
        if pd.api.types.is_object_dtype(frame[col]) and pd.api.types.infer_dtype(
            frame[col], skipna=True
        ) not in {
            "string",
            "integer",
            "boolean",
            "floating",
            "datetime",
            "date",
            "empty",
            "mixed-integer-float",
        }:
            raise ValueError("Expected scalar fields")
    return frame


def _worker():
    import resource

    for kind, limit in [
        (resource.RLIMIT_CPU, 12),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_FSIZE, MAX_RESULT),
    ]:
        resource.setrlimit(kind, (limit, limit))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    frame = _decode(sys.stdin.buffer.read(MAX_BYTES + 1), sys.argv[1])
    # Only transmit primitive values. Reject frames too large to read back safely.
    # Standard JSON encoding preserves binary64 precision, including tiny values.
    values = frame.astype(object).where(frame.notna(), None)
    message = json.dumps(
        {"columns": frame.columns.tolist(), "data": values.values.tolist()},
        default=lambda value: value.isoformat(),
        allow_nan=False,
        separators=(",", ":"),
    )
    if len(message) > MAX_RESULT:
        raise ValueError("Response too large")
    sys.stdout.write(message)


def load_frame(blob, suffix):
    import pandas as pd
    from fastapi import HTTPException

    if (
        suffix not in {".xlsx", ".csv", ".parquet", ".json"}
        or not 0 < len(blob) <= MAX_BYTES
    ):
        raise HTTPException(422, "Expected nonempty CSV, XLSX, JSON or Parquet")
    if not SLOTS.acquire(timeout=5):
        raise HTTPException(503, "Parser busy. Try again shortly.")
    try:
        with (
            tempfile.TemporaryDirectory() as directory,
            tempfile.TemporaryFile() as output,
        ):
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), suffix],
                input=blob,
                stdout=output,
                stderr=subprocess.DEVNULL,
                cwd=directory,
                env={
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "HOME": directory,
                    "TMPDIR": directory,
                },
                timeout=20,
                check=False,
            )
            if result.returncode or output.tell() > MAX_RESULT:
                raise ValueError("Parser failed")
            output.seek(0)
            obj = json.load(output)
            return pd.DataFrame(obj["data"], columns=obj["columns"])
    except (subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        raise HTTPException(
            422,
            "Invalid or oversized dataset. Use a flat table with unique headers, up to 500 columns and 3 million cells.",
        ) from None
    finally:
        SLOTS.release()


if __name__ == "__main__":
    _worker()
