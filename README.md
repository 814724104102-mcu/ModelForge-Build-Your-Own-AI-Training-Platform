# ModelForge AI

**From Raw Data to Deployed Intelligence.** A local-first AutoML workbench. Create a project, load Iris with Add sample, select species under Train model, and launch Quick mode. Inspect the cross-validation leaderboard and held-out metrics, try Playground, then activate or revoke a private REST endpoint. See the [project map and technical report](docs/MAP.md) for coverage and limitations.

## Run on macOS or Linux

Use Node 24 and uv with Python 3.12. On Mac with Homebrew, install uv and node@24 and put the keg's bin directory on PATH. Run from this repository root.

```sh
uv sync --locked --python 3.12 --all-extras
npm ci --prefix frontend
uv run alembic upgrade head
uv run uvicorn backend.main:app --reload
```

In a second terminal run `npm --prefix frontend run dev -- -H 127.0.0.1 -p 3001`. Open port 3001 on localhost. The small measurements.csv file is for testing uploads only. Choose a built-in sample for training. Upload again under the same name to retain both versions. Expand a row to download it. For a lighter install omit --all-extras and avoid the four optional estimators. On Apple Silicon use native arm64 Python and install libomp with Homebrew for tree boosters.

### Local Docker stack

Set POSTGRES_PASSWORD in a private .env file at the repository root using a fresh random hex value. From a clean machine run `docker compose -f docker-compose.yml -f compose.app.yaml up --build`. This starts PostgreSQL, Redis, migrations, API, worker and web with core estimators. The web UI listens on localhost port 3000 and Swagger on port 8000 at /docs. Stop conflicting host processes first. Use the same Compose files with down to stop and retain volumes.

For host development without Redis the API dispatches to one background thread. To use Celery start the base Compose services and export REDIS_URL=redis://127.0.0.1:56379/0 in both shells before startup. Run `uv run python -m celery -A backend.jobs:celery worker -P solo -c 1` from the repository root with the same database URL and data directory as the API. Restart the worker after engine edits. If runs stay queued check the worker log and broker settings, cancel stale runs and replay them. The solo pool uses cooperative cancellation between trials.

SQLite and private local files work offline after dependency installation. Mac and Apple Silicon execution have not been tested.

### PostgreSQL option

For a fresh installation with Docker Desktop, before migrations run the following in the backend shell. Keep the generated password in a local password manager for subsequent starts. Changing the environment variable won't rotate an existing database password.

```sh
export POSTGRES_PASSWORD="$(openssl rand -hex 32)"
docker compose up -d
docker compose exec db pg_isready -U postgres
export DATABASE_URL="postgresql+psycopg://postgres:$POSTGRES_PASSWORD@127.0.0.1:55432/postgres"
```

Wait for readiness, then migrate and start with this same URL. A different database has separate accounts. If port 55432 is already occupied, check for an existing Compose instance. Back up both database and object files together.

### Architecture and API

```mermaid
flowchart LR
 Browser --> Next
 Next -->|/api| FastAPI
 FastAPI --> SQLAlchemy --> PostgreSQL
 FastAPI --> Files[Private disk or MinIO]
 FastAPI --> Redis --> Celery
 Celery --> PostgreSQL
 Celery --> Files
 Celery --> AutoML
 FastAPI -->|optional token verification| Supabase
```

```mermaid
erDiagram
 USERS ||--o{ SESSIONS : owns
 USERS ||--o| RECOVERY : rotates
 WORKSPACES ||--o| PROFILES : displays
 WORKSPACES ||--o{ API_KEYS : authorizes
 WORKSPACES ||--o{ ACTIVITY_LOGS : records
 USERS ||--o{ WORKSPACES : owns
 WORKSPACES ||--o{ PROJECTS : contains
 PROJECTS ||--o{ DATASETS : contains
 DATASETS ||--o{ VERSIONS : retains
 VERSIONS ||--o{ RUNS : trains
 RUNS ||--o{ INFERENCES : logs
```

UUID keys identify records. The API resolves ownership from the authenticated session. Argon2 hashes local passwords. Only token digests persist for eight-hour sessions. Random object keys separate file paths from display names.

Use Swagger on backend port 8000 at /docs. POST /api/auth/register or /api/auth/login with email and password JSON, then retain the cookie. GET /api/home lists account projects and versions. POST /api/projects with a name, then POST /api/projects/{id}/files with multipart field file. GET /api/files/{version_id} returns original bytes. POST /api/logout revokes the local session.

See .env.example for optional exported settings. Use matching Supabase URL and publishable key pairs in both shells before building. Never expose service-role keys. Enable Google and allow the app redirect in Supabase. MinIO requires a precreated private datasets bucket and endpoint host with port. Keep TLS enabled. Changing storage does not migrate old objects.

### Checks

Run `npm --prefix frontend run lint` and `npm --prefix frontend test` for ESLint and Vitest. See [backup and retention](docs/BACKUPS.md), [verified export formats](docs/EXPORTS.md) and the [technical map](docs/MAP.md) for operating limits. Confirm Supabase's password recovery redirect allowlist includes the app root when using hosted login.

Run `uv run python -m pytest`, `uv run ruff check backend tests` and `npm --prefix frontend run build`. With development servers running, enter frontend and run `npx playwright install chromium` then `npx playwright test`. Set CHROMIUM to use an existing executable. Use a disposable database since each run registers an account.

## Progress and release gates

- [x] Local registration, login, logout, account isolation, project creation, real counts, CSV/XLSX/JSON/Parquet ingestion and original download tested on Linux.
- [x] Account & activity supports display names, 25 recent events and revocable read keys for GET /api/v1/projects via X-API-Key. Copy the secret when issued. Only the hash persists.
- [x] Local recovery and deletion tested via API. Generate and securely save a single-use recovery code before losing access. Reset invalidates active sessions and keys. Password-confirmed deletion removes account records and then deletes files. A storage failure after commit can leave orphan files.
- [x] Access and limits. Owners can grant viewer and reviewer roles by workspace ID. Viewers see validation summaries. Reviewers can also submit predictions. Raw uploads, deployment keys and release changes remain owner-only. Resource-bounded parser subprocesses, storage quotas and cross-site POST rejection are enabled. Authentication limits are shared through RATE_LIMIT_REDIS_URL in Compose, or local to each process by default. A proxy may make users share an IP limit.
- [ ] Phase 1 partial. Verify Supabase email, recovery, Google OAuth and MinIO using provider credentials. Complete provider account deletion and an independent security review before public exposure. Parser subprocesses are not filesystem or network sandboxes.
- [x] Phase 2 core. Profiles, quality scoring, charts, immutable transformations, fold-fitted preprocessing, PCA, mutual information, recursive feature elimination and tree selection.
- [x] Phase 3 core. Classification and regression, baselines, validation leaderboard and held-out evaluation. Optional CPU boosters and PyTorch require the boosted and neural extras.
- [x] Phase 4 core. Celery, Redis, Optuna, progress, cooperative cancellation and optional local MLflow registration.
- [x] Phase 5 core. Permutation, SHAP, LIME, predictions, serialized pipeline round trips and eligible ONNX and PyTorch state exports.
- [x] Phase 6 core. Registry, key-authenticated serving, request monitoring, drift analysis, version switching, rollback and labeled outcome feedback.
- [ ] Phase 7 partial. Evidence-based Copilot, ensembles, clustering, anomaly detection, forecasting, a visual training graph, subgroup comparisons and health and cost indicators implemented. Meta-learning and arbitrary workflow graphs remain pending.
- [ ] Phase 8 partial. Tests, reports, local container definitions and docs included. See the project map for remaining production gates.

CI definition included. Hosted CI and external providers have not been validated. Keep services on loopback.
