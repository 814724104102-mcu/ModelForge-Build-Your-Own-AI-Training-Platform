import hashlib
import os
import secrets
import time
from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .database import (
    AccessKey,
    Activity,
    Dataset,
    Profile,
    Project,
    Recovery,
    Run,
    SessionToken,
    User,
    Version,
    Workspace,
    engine,
)
from .ingestion import MAX_BYTES, load_frame
from .limits import RequestLimits

app = FastAPI(title="ModelForge AI")
app.add_middleware(RequestLimits)
passwords = PasswordHasher()
root = Path(os.getenv("DATA_DIR", ".storage"))
supabase = os.getenv("SUPABASE_URL")


def db():
    with Session(engine) as s:
        yield s


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def quota(name, default):
    limit = int(os.environ.get(name, default))
    if limit <= 0:
        raise ValueError(f"{name} must be positive")
    return limit


def reserve(s, w):
    # Serialize quota checks and writes on the workspace row across API processes.
    q = s.query(Workspace).filter_by(id=w)
    if s.get_bind().dialect.name == "sqlite":
        q.update({Workspace.id: Workspace.id}, synchronize_session=False)
    if not q.with_for_update().first():
        raise HTTPException(404)


def remove_object(key):
    client = storage()
    if client:
        client.remove_object("datasets", key)
    else:
        (root / key).unlink(missing_ok=True)


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)


class Name(BaseModel):
    name: str = Field(min_length=1, max_length=100, pattern=r"\S")


def create(s, identity, password=None):
    u = User(identity=identity, password=password)
    s.add(u)
    try:
        s.flush()
        s.add(Workspace(owner=u.id))
        s.commit()
    except IntegrityError:
        raise HTTPException(409, "Account exists")
    return u


@app.post("/api/auth/{action}")
def auth(action: str, data: Credentials, response: Response, s: Session = Depends(db)):
    if supabase or action not in ("register", "login"):
        raise HTTPException(404)
    email = data.email.lower()
    if action == "register":
        u = create(s, email, passwords.hash(data.password))
    else:
        u = s.query(User).filter_by(identity=email).first()
        try:
            if (
                not u
                or not u.password
                or not passwords.verify(u.password, data.password)
            ):
                raise HTTPException(401, "Invalid credentials")
        except VerifyMismatchError:
            raise HTTPException(401, "Invalid credentials")
    token = secrets.token_urlsafe(32)
    s.add(
        SessionToken(owner=u.id, digest=digest(token), expires=int(time.time()) + 28800)
    )
    s.commit()
    response.set_cookie(
        "forge",
        token,
        httponly=True,
        samesite="strict",
        max_age=28800,
        secure=os.getenv("HTTPS") == "1",
    )
    return {"email": email}


def workspace(request: Request, s: Session = Depends(db)):
    if supabase:
        r = httpx.get(
            supabase + "/auth/v1/user",
            headers={
                "apikey": os.environ["SUPABASE_KEY"],
                "Authorization": request.headers.get("authorization", ""),
            },
            follow_redirects=False,
        )
        if r.status_code != 200:
            raise HTTPException(401)
        identity = "supabase:" + str(UUID(r.json()["id"]))
        user = s.query(User).filter_by(identity=identity).first() or create(s, identity)
        owner = user.id
    else:
        t = (
            s.query(SessionToken)
            .filter_by(digest=digest(request.cookies.get("forge", "")))
            .first()
        )
        if not t or t.expires <= time.time():
            raise HTTPException(401)
        owner = t.owner
    return s.query(Workspace).filter_by(owner=owner).one().id


@app.post("/api/logout")
def logout(request: Request, response: Response, s: Session = Depends(db)):
    s.query(SessionToken).filter_by(
        digest=digest(request.cookies.get("forge", ""))
    ).delete()
    s.commit()
    response.delete_cookie("forge")


class Password(BaseModel):
    password: str = Field(min_length=10, max_length=128)


class Reset(Credentials):
    code: str = Field(min_length=32, max_length=100)


@app.post("/api/auth-local/reset")
def reset(data: Reset, s: Session = Depends(db)):
    if supabase:
        raise HTTPException(404)
    user = (
        s.query(User).filter_by(identity=data.email.lower()).with_for_update().first()
    )
    if (
        not user
        or not s.query(Recovery)
        .filter_by(owner=user.id, digest=digest(data.code))
        .delete()
    ):
        raise HTTPException(401, "Invalid recovery details")
    user.password = passwords.hash(data.password)
    s.query(SessionToken).filter_by(owner=user.id).delete()
    wid = s.query(Workspace.id).filter_by(owner=user.id).scalar()
    s.query(AccessKey).filter_by(workspace=wid).delete()
    s.query(Run).filter_by(workspace=wid).update({Run.token: None})
    s.add(
        Activity(workspace=wid, action="Reset password and revoked sessions and keys")
    )
    s.commit()
    return True


@app.post("/api/account/{operation}")
def account(
    operation: str,
    data: Password,
    response: Response,
    w=Depends(workspace),
    s: Session = Depends(db),
):
    if supabase or operation not in ("recovery", "delete"):
        raise HTTPException(404)
    user = (
        s.query(User).join(Workspace).filter(Workspace.id == w).with_for_update().one()
    )
    try:
        passwords.verify(user.password, data.password)
    except VerifyMismatchError:
        raise HTTPException(401, "Invalid password")
    if operation == "recovery":
        token = secrets.token_urlsafe(32)
        s.query(Recovery).filter_by(owner=user.id).delete()
        s.add(Recovery(owner=user.id, digest=digest(token)))
        s.add(Activity(workspace=w, action="Rotated recovery code"))
        s.commit()
        return {"token": token}
    keys = (
        s.query(Version.key)
        .join(Dataset)
        .join(Project)
        .filter(Project.workspace == w)
        .all()
    )
    keys.extend(
        s.query(Run.artifact)
        .filter(Run.workspace == w, Run.artifact.is_not(None))
        .all()
    )
    s.delete(user)
    s.commit()
    response.delete_cookie("forge")
    for (key,) in keys:
        remove_object(key)
    return True


@app.post("/api/profile")
def profile(data: Name, w=Depends(workspace), s: Session = Depends(db)):
    row = s.query(Profile).filter_by(workspace=w).first() or Profile(workspace=w)
    row.name = data.name.strip()
    s.add_all([row, Activity(workspace=w, action="Updated profile")])
    s.commit()
    return True


@app.post("/api/keys")
def issue(data: Name, w=Depends(workspace), s: Session = Depends(db)):
    reserve(s, w)
    if s.query(AccessKey).filter_by(workspace=w).count() >= quota(
        "WORKSPACE_API_KEYS", 25
    ):
        raise HTTPException(409, "Workspace API key quota reached")
    token = "mf_" + secrets.token_urlsafe(32)
    s.add_all(
        [
            AccessKey(workspace=w, name=data.name.strip(), digest=digest(token)),
            Activity(workspace=w, action="Issued read key"),
        ]
    )
    s.commit()
    return {"token": token}


@app.post("/api/keys/{kid}/revoke")
def revoke(kid: UUID, w=Depends(workspace), s: Session = Depends(db)):
    if not s.query(AccessKey).filter_by(workspace=w, id=str(kid)).delete():
        raise HTTPException(404)
    s.add(Activity(workspace=w, action="Revoked read key"))
    s.commit()
    return True


@app.get("/api/v1/projects")
def inventory(request: Request, s: Session = Depends(db)):
    key = (
        s.query(AccessKey)
        .filter_by(digest=digest(request.headers.get("X-API-Key", "")))
        .first()
    )
    if not key:
        raise HTTPException(401)
    return [
        {"id": p.id, "name": p.name}
        for p in s.query(Project).filter_by(workspace=key.workspace)
    ]


@app.get("/api/home")
def home(w=Depends(workspace), s: Session = Depends(db)):
    projects = (
        s.query(Project).filter_by(workspace=w).order_by(Project.created.desc()).all()
    )
    files = (
        s.query(Version, Dataset)
        .join(Dataset)
        .join(Project)
        .filter(Project.workspace == w)
        .order_by(Version.created.desc())
        .all()
    )
    return {
        "profile": s.query(Profile.name).filter_by(workspace=w).scalar() or "",
        "keys": [
            {"id": k.id, "name": k.name}
            for k in s.query(AccessKey).filter_by(workspace=w)
        ],
        "activity": [
            {"action": a.action, "created": a.created}
            for a in s.query(Activity)
            .filter_by(workspace=w)
            .order_by(Activity.created.desc())
            .limit(25)
        ],
        "projects": [{"id": p.id, "name": p.name} for p in projects],
        "files": [
            {
                "id": v.id,
                "project": d.project,
                "name": d.name,
                "rows": v.rows,
                "columns": v.columns,
                "size": v.size,
                "created": v.created,
            }
            for v, d in files
        ],
    }


@app.post("/api/projects")
def project(data: Name, w=Depends(workspace), s: Session = Depends(db)):
    reserve(s, w)
    if s.query(Project).filter_by(workspace=w).count() >= quota(
        "WORKSPACE_PROJECTS", 100
    ):
        raise HTTPException(409, "Workspace project quota reached")
    p = Project(workspace=w, name=data.name.strip())
    s.add(p)
    s.add(Activity(workspace=w, action="Created project " + p.name))
    s.commit()
    return p.id


def storage():
    if os.getenv("MINIO_ENDPOINT"):
        from minio import Minio

        return Minio(
            os.environ["MINIO_ENDPOINT"],
            access_key=os.environ["MINIO_ACCESS"],
            secret_key=os.environ["MINIO_SECRET"],
            secure=os.getenv("MINIO_TLS", "1") == "1",
        )


def save(key, b):
    client = storage()
    if client:
        client.put_object("datasets", key, BytesIO(b), len(b))
    else:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(
            root / key, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)
        ) as stream:
            try:
                stream.write(b)
                stream.flush()
            except OSError:
                (root / key).unlink(missing_ok=True)
                raise


def read(key):
    client = storage()
    if client:
        with client.get_object("datasets", key) as obj:
            return obj.read()
    return (root / key).read_bytes()


@app.post("/api/projects/{pid}/files")
def upload(pid: UUID, file: UploadFile, w=Depends(workspace), s: Session = Depends(db)):
    if not s.query(Project).filter_by(id=str(pid), workspace=w).first():
        raise HTTPException(404)
    name = Path(file.filename or "").name
    if not name or len(name) > 200 or any(ord(c) < 32 for c in name):
        raise HTTPException(422, "Invalid dataset name")
    b = file.file.read(MAX_BYTES + 1)
    if len(b) > MAX_BYTES:
        raise HTTPException(413, "10 MiB limit")
    frame = load_frame(b, Path(name).suffix.lower())
    reserve(s, w)
    used, count = (
        s.query(func.sum(Version.size), func.count(Version.id))
        .join(Dataset)
        .join(Project)
        .filter(Project.workspace == w)
        .one()
    )
    if count >= quota("WORKSPACE_VERSIONS", 250) or (used or 0) + len(b) > quota(
        "WORKSPACE_DATA_BYTES", 268435456
    ):
        raise HTTPException(409, "Workspace dataset quota reached")
    d = s.query(Dataset).filter_by(project=str(pid), name=name).first()
    if not d:
        d = Dataset(project=str(pid), name=name)
        s.add(d)
        s.flush()
    key = uuid4().hex
    v = Version(
        dataset=d.id,
        key=key,
        size=len(b),
        rows=len(frame),
        columns=frame.columns.tolist(),
    )
    s.add(v)
    s.add(Activity(workspace=w, action="Uploaded dataset version"))
    s.flush()
    vid = v.id
    save(key, b)
    try:
        s.commit()
    except Exception:
        s.rollback()
        # A lost commit acknowledgement must not remove an already committed upload.
        if not s.query(Version.id).filter_by(key=key).first():
            remove_object(key)
        raise
    return vid


@app.get("/api/files/{vid}")
def download(vid: UUID, w=Depends(workspace), s: Session = Depends(db)):
    v = (
        s.query(Version)
        .join(Dataset)
        .join(Project)
        .filter(Project.workspace == w, Version.id == str(vid))
        .first()
    )
    if not v:
        raise HTTPException(404)
    return StreamingResponse(
        BytesIO(read(v.key)),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": "attachment",
            "X-Content-Type-Options": "nosniff",
        },
    )


from . import fairness, insights, operations, registry, studio

app.include_router(studio.router)
app.include_router(registry.router)
app.include_router(fairness.router)
app.include_router(insights.router)
app.include_router(operations.router)
