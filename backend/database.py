import os
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    id = sa.Column(
        sa.Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    created = sa.Column(sa.DateTime, server_default=sa.func.now(), nullable=False)


def ref(table):
    return sa.Column(
        sa.Uuid(as_uuid=False),
        sa.ForeignKey(table + ".id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )


class Run(Base):
    __tablename__ = "runs"
    workspace = ref("workspaces")
    version = ref("versions")
    config = sa.Column(sa.JSON, nullable=False)
    status = sa.Column(sa.String(20), default="queued", index=True)
    progress = sa.Column(sa.JSON, default=dict)
    report = sa.Column(sa.JSON)
    error = sa.Column(sa.String(300))
    artifact = sa.Column(sa.String(64))
    checksum = sa.Column(sa.String(64))
    reference = sa.Column(sa.JSON)
    token = sa.Column(sa.String(64))
    heartbeat = sa.Column(sa.DateTime)
    attempt = sa.Column(sa.Integer, nullable=False, server_default="0")


class Member(Base):
    __tablename__ = "project_members"
    project = ref("projects")
    workspace = ref("workspaces")
    role = sa.Column(sa.String(16), nullable=False)
    __table_args__ = (sa.UniqueConstraint("project", "workspace"),)


class Release(Base):
    __tablename__ = "releases"
    endpoint = ref("runs")
    model = ref("runs")
    number = sa.Column(sa.Integer, nullable=False)
    __table_args__ = (sa.UniqueConstraint("endpoint", "number"),)


class Inference(Base):
    __tablename__ = "inferences"
    run = ref("runs")
    count = sa.Column(sa.Integer, nullable=False)
    latency = sa.Column(sa.Float, nullable=False)
    public = sa.Column(sa.Boolean, nullable=False)
    failed = sa.Column(sa.Boolean, nullable=False)
    histogram = sa.Column(sa.JSON)
    outcome = sa.Column(sa.Float)
    pending = sa.Column(sa.String(80))
    __table_args__ = (sa.Index("request_window", "run", "public", "created"),)


class Recovery(Base):
    __tablename__ = "recovery"
    owner = ref("users")
    digest = sa.Column(sa.String(64), nullable=False)
    __table_args__ = (sa.UniqueConstraint("owner"),)


class AccessKey(Base):
    __tablename__ = "api_keys"
    workspace = ref("workspaces")
    name = sa.Column(sa.String(100), nullable=False)
    digest = sa.Column(sa.String(64), unique=True, nullable=False)


class Activity(Base):
    __tablename__ = "activity_logs"
    workspace = ref("workspaces")
    action = sa.Column(sa.String(200), nullable=False)


class Profile(Base):
    __tablename__ = "profiles"
    workspace = ref("workspaces")
    name = sa.Column(sa.String(100), nullable=False)
    __table_args__ = (sa.UniqueConstraint("workspace"),)


class User(Base):
    __tablename__ = "users"
    identity = sa.Column(sa.String, unique=True, nullable=False)
    password = sa.Column(sa.String)


class SessionToken(Base):
    __tablename__ = "sessions"
    owner = ref("users")
    digest = sa.Column(sa.String, unique=True)
    expires = sa.Column(sa.BigInteger)


class Workspace(Base):
    __tablename__ = "workspaces"
    owner = ref("users")


class Project(Base):
    __tablename__ = "projects"
    workspace = ref("workspaces")
    name = sa.Column(sa.String(100), nullable=False)


class Dataset(Base):
    __tablename__ = "datasets"
    project = ref("projects")
    name = sa.Column(sa.String, nullable=False)
    __table_args__ = (sa.UniqueConstraint("project", "name"),)


class Version(Base):
    __tablename__ = "versions"
    dataset = ref("datasets")
    key = sa.Column(sa.String, unique=True)
    size = sa.Column(sa.Integer)
    rows = sa.Column(sa.Integer)
    columns = sa.Column(sa.JSON)


url = os.getenv("DATABASE_URL", "sqlite:///forge.db")
engine = sa.create_engine(url)
if url.startswith("sqlite"):

    @sa.event.listens_for(engine, "connect")
    def foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")
