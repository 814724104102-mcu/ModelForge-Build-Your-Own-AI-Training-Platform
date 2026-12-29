FROM python:3.12-slim
WORKDIR /forge
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt PIP_CERT=/etc/ssl/certs/ca-certificates.crt pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt uv sync --locked
COPY backend backend
COPY ml_engine ml_engine
COPY migrations migrations
COPY alembic.ini .
ENV PATH="/forge/.venv/bin:$PATH"
RUN useradd --create-home forge && mkdir /store && chown forge /store && chmod -R a+rX backend ml_engine migrations alembic.ini pyproject.toml
USER forge
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0"]
