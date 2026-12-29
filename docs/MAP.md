# ModelForge AI • project map and technical report

The implementation uses the repository root as the monorepo. The application is intended for private development on trusted tabular datasets. The roadmap below separates working paths from open requirements. Development continued on local ML capabilities while external identity and object-store validation remained blocked.

| Responsibility | Implementation | Validation |
|---|---|---|
| Accounts and workspaces | backend/main.py, database.py, migrations | tests/test_api.py |
| Explorer and immutable derived versions | backend/studio.py, frontend/app/Studio.tsx | tests/test_studio.py |
| Supervised training | ml_engine/engine.py and neural.py | tests/test_engine.py |
| Async dispatch and registry | backend/jobs.py and registry.py | tests/test_registry.py, frontend/ml.spec.ts |
| Explanations and drift | ml_engine/explain.py and drift.py | tests/test_explain.py and test_drift.py |
| Serving, reports and bundle | backend/registry.py and reports.py | tests/test_registry.py |
| Interface | frontend/app/page.tsx, Lab.tsx, Studio.tsx | frontend/workflow.spec.ts and ml.spec.ts |
| Infrastructure | infrastructure/, compose.app.yaml, docker-compose.yml | Compose validation and image builds |

## Experiment lifecycle

1. A browser session creates projects. Each upload stores an opaque object reference and a UUID version. The quality score is 100 minus 50 times the missing-cell fraction, 30 times the duplicate-row fraction and 20 times the constant-column fraction. This heuristic does not detect leakage or guarantee suitability.
2. Explore the version, preview deterministic edits and commit a new CSV. Never use an outcome-derived field as an input. The studio also offers independent clustering, isolation forest and time-ordered trend analysis. Those analyses produce downloadable results and are outside the supervised registry.
3. Choose a target, task, seed and optimization budget. Learned imputation, scaling and encoding run inside the fitted pipelines. A held-out test partition stays outside validation and Optuna selection. Compare models within a run on the same metric. Negative MAE is maximized. Repeatedly selecting configurations using the displayed test score compromises the holdout.
4. A run moves through queued, running and complete, failed or cancelled. The API uses a thread when REDIS_URL is absent. With a broker the API and worker must share database and storage configuration. Trial-boundary cancellation does not immediately interrupt a long estimator fit. Compose runs one Celery Beat scheduler. It checks every minute for unclaimed jobs older than three minutes and worker leases older than 17 minutes. An abandoned job retries once from scratch. Run only one scheduler. Host workers can use `uv run python -m celery -A backend.jobs:celery beat` in another shell. Without a scheduler, cancel and replay abandoned jobs manually.
5. Each completed run stores its winning pipeline and SHA-256 checksum. Checksums detect corruption under a trusted database. Never open untrusted joblib files. Keep database and artifact writes restricted. A replay uses current code and installed libraries. Preserve the source revision and lockfiles to reproduce the environment.
6. Permutation importance measures a change in model performance. Local Kernel SHAP and LIME use bounded feature masks with development examples. They approximate model behavior and do not prove causation. The local explainer supports at most 40 features.
7. The owner can route an endpoint to a compatible completed run trained on the same dataset version. Select a previous run to roll back without changing the token or URL. A stale revision is rejected. The endpoint's own activation controls reachability. Deactivating a candidate's separate endpoint does not undo a route pointing to that candidate. Monitor the actual served version using X-Model-Version. The service does not publish cloud endpoints.
8. Request history stores count, duration, success and channel. Drift compares input and predicted distributions using binned PSI and Jensen–Shannon divergence on up to 500 recent successful deployed requests. Categorical hash collisions can hide shifts. Alerts require at least 50 rows on each side. No production accuracy is inferred without labels.
9. Copilot answers from the selected report using deterministic rules. Set OLLAMA_MODEL in the API environment for optional loopback generation on port 11434. It receives the question and a summary, not training records. Generated language can be wrong. Check the evidence.

## Integration

Under Deployment, use Version routing & verified outcomes. Collect X-Prediction-ID and X-Model-Version from single-record predictions. As the owner submit one observed label under the served version. Classification compares a label digest, regression uses the stored numeric prediction, and the pending value is cleared on submission. The API reports accuracy or mean absolute error only on labeled predictions. Positive degradation indicates worse performance than on the holdout. Voluntary feedback may be biased. See [retention](BACKUPS.md) for cleanup.

Swagger is served by FastAPI at /docs. A workspace read key only lists projects. A model key authorizes one active run. Supply application/json and X-API-Key. Get the schema first, then provide all feature names for each record. The prediction and batch-predict endpoints accept up to 1,000 records and a 1 MiB body. The current limit is 60 logged public prediction requests per minute per run. Invalid authentication and validation failures are not all counted.

```sh
export MODEL_URL="http://127.0.0.1:8000/api/v1/models/$MODEL_ID"
curl -fsS -H "X-API-Key: $MODEL_KEY" "$MODEL_URL/metadata"
curl -fsS -H "X-API-Key: $MODEL_KEY" -H 'Content-Type: application/json' --data-binary @request.json "$MODEL_URL/predict"
```

Wrap the bundle's example.json array in an object under the records key for request.json. The offline prediction script reads the array directly.

```python
import json, os, urllib.request
request = urllib.request.Request(os.environ["MODEL_URL"] + "/predict",
    data=open("request.json", "rb").read(),
    headers={"X-API-Key": os.environ["MODEL_KEY"], "Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=30) as response:
    print(json.load(response))
```

```js
const response = await fetch(process.env.MODEL_URL + "/predict", {
  method: "POST",
  headers: {"Content-Type":"application/json", "X-API-Key":process.env.MODEL_KEY},
  body: JSON.stringify({records})
})
if (!response.ok) throw new Error(String(response.status))
console.log(await response.json())
```

```java
var request = java.net.http.HttpRequest.newBuilder(java.net.URI.create(System.getenv("MODEL_URL") + "/predict"))
    .header("Content-Type", "application/json").header("X-API-Key", System.getenv("MODEL_KEY"))
    .POST(java.net.http.HttpRequest.BodyPublishers.ofFile(java.nio.file.Path.of("request.json"))).build();
var result = java.net.http.HttpClient.newHttpClient().send(request, java.net.http.HttpResponse.BodyHandlers.ofString());
System.out.println(result.body());
```

## Model review

Open the visual pipeline in Train model. The graph accepts the supervised workflow's defined connections. Breaking the graph prevents submission. Feature transformations with learned parameters must remain inside the cross-validation pipeline. The trained model, settings and run version are available through Experiments.

The health indicator is the unweighted mean of available components on a 0–100 scale. Clamp each fraction to [0,1] and multiply by 100. Validation uses the selected cross-validation score. For negative MAE use 1 minus MAE divided by the absolute baseline error (floor 1e-12). The same error scale normalizes the gap and standard deviation for this metric. Otherwise the scale is 1. Generalization is 1 minus the absolute validation-to-test gap divided by scale. Stability is 1 minus the validation standard deviation divided by scale. Efficiency is 1 / (1 + milliseconds per row / 10). Data quality uses the dataset formula above. Distribution stability is 1 minus the largest observed PSI when enough traffic exists. Do not tune on this indicator because it incorporates test performance.

Costs use the entered USD hourly rate times summed estimator search seconds divided by 3600, or rate times monthly requests times measured milliseconds per row divided by 3,600,000. These figures assume continuous compute billing and do not include infrastructure overhead. Memory is a worker snapshot. Subgroup comparisons are descriptive holdout results, with small-group and missing-denominator warnings. They are not a fairness certification.

## Optional operations

Install the tracking extra on the worker with `uv sync --locked --all-extras`. Set MLFLOW_TRACKING_URI to a trusted private endpoint or an absolute local SQLite URI, e.g. `sqlite:////tmp/forge-tracking.db` for disposable experiments. With thread execution set it on the API instead. Tracking mirrors the fitted pipeline and metadata into the ModelForge experiment. Inspect the resulting registration ID or failure in Health & compute estimates. Restrict tracker access to trusted administrators. The mirror has a separate retention policy. Removing an account does not purge MLflow artifacts. Custom estimators may fail registration independently of local serving.

To add monitoring, set a strong GRAFANA_PASSWORD in the private environment and append `-f compose.monitoring.yaml` after `-f compose.app.yaml` before the Compose subcommand. Open Grafana on local port 3300 and use the admin account. The ModelForge operations dashboard uses a private exporter and Prometheus. It shows aggregate values across workspaces, without model names, labels, raw predictions or keys. Metrics reflect retained rows and may decrease after deletion. The API's authenticated request history remains scoped to individual model owners.

## Remaining delivery gates

- Identity and security. Verify Supabase, Google OAuth and MinIO with real credentials. Test identity deletion, configure trusted ingress, restrict parser filesystem and network access, and audit the production deployment. Keep the app private until reviewed.
- Data science. Cross-fitted target encoding, SMOTE, general group splits, pruning, GPU support, mid-trial checkpoint recovery and calibration remain open. See [export compatibility](EXPORTS.md). The Docker image uses the core ML dependencies. Install optional extras in both API and worker for boosted and torch models.
- Operations. Validate multi-worker failure handling under load, live disaster recovery, remote MLflow and custom estimator registration. Resolve third-party deprecation and convergence warnings.
- Product. Expand the dashboard and studio into the requested full page set. Unrestricted graph editing, learned recommendations, advanced report graphics and external provider adapters remain open. Verify macOS, Apple Silicon and hosted CI separately.

