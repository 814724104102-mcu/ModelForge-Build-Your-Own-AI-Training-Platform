import os
import time
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.database import Base, SessionToken, Version
from backend.maintenance import retention


def test_maintenance(tmp_path):
    db = create_engine("sqlite://")
    Base.metadata.create_all(db)
    live = tmp_path / uuid4().hex
    stale = tmp_path / uuid4().hex
    for item in (live, stale):
        item.touch()
        os.utime(item, (1, 1))
    fresh = tmp_path / uuid4().hex
    fresh.touch()
    with Session(db) as s:
        s.add(Version(dataset=str(uuid4()), key=live.name))
        s.add(SessionToken(owner=str(uuid4()), expires=int(time.time()) - 10))
        s.commit()
        assert retention(s, tmp_path, 1)["old_orphans"] == 1
        assert stale.exists() and s.query(SessionToken).count() == 1
        retention(s, tmp_path, 1, True)
        assert not stale.exists() and live.exists() and fresh.exists()
        assert s.query(SessionToken).count() == 0
        s.add(Version(dataset=str(uuid4()), key=uuid4().hex))
        s.commit()
        with pytest.raises(ValueError, match="missing"):
            retention(s, tmp_path, 1, True)
