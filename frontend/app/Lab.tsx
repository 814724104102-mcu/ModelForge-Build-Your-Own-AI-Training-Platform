import { useEffect, useState } from "react";
import {
  ArrowRight,
  Download,
  Play,
  Send,
  Rocket,
  Square,
  Activity,
} from "lucide-react";
import Papa from "papaparse";
import Pipeline from "./Pipeline";
import Fairness from "./Fairness";
import Insights from "./Insights";
import { Rollout } from "./Operations";

import type { Api } from "./page";
type Field = { name: string; type: string; example: string | number };
type Run = {
  config: object;
  id: string;
  version: string;
  target: string;
  status: string;
  created: string;
  error?: string;
  active: boolean;
  count: number;
  latency: number;
  progress?: {
    elapsed?: number;
    memory?: number;
    cpu?: number;
    algorithm?: string;
    completed?: number;
    total?: number;
    score?: number;
  };
  report?: {
    task: string;
    target: string;
    schema: Field[];
    metric: string;
    winner: string;
    leaderboard: {
      algorithm: string;
      score: number;
      std: number;
      seconds: number;
      params: object;
    }[];
    test: Record<string, unknown>;
    importance: { feature: string; importance: number }[];
    trials: object[];
    seed: number;
    model_bytes: number;
    latency_ms: number;
    excluded: unknown;
    train_rows: number;
    test_rows: number;
    folds: number;
  };
};
type Props = {
  file: { id: string; columns: string[] };
  api: Api;
  active: number;
  navigate: (n: number) => void;
};
const display = (value: unknown) =>
  typeof value === "number"
    ? Number(value.toFixed(5)).toString()
    : typeof value === "string"
      ? value
      : JSON.stringify(value);
function save(data: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(data);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
import { configuration, parseBatch } from "./forms";
function option(name: string, title: string, values: string[]) {
  return (
    <label>
      {title}
      <select name={name}>
        {values.map((v) => (
          <option key={v} value={v}>
            {v.replaceAll("_", " ")}
          </option>
        ))}
      </select>
    </label>
  );
}
export function OverviewMetrics({ api }: { api: Api }) {
  const [runs, set] = useState<Run[]>();
  const [message, warn] = useState("");
  useEffect(() => {
    let alive = true;
    async function update() {
      try {
        const data = await api("runs");
        if (alive) {
          set(data);
          warn("");
        }
      } catch (e) {
        if (alive) warn((e as Error).message);
      }
    }
    void update();
    const interval = setInterval(update, 12000);
    return () => {
      alive = false;
      clearInterval(interval);
    };
  }, [api]);
  if (message) return <p role="alert">{message}</p>;
  if (!runs?.length) return null;
  const completed = runs.filter((r) => r.report);
  const running = runs.filter(
    (r) => r.status === "running" || r.status === "queued",
  );
  const byModel = completed.reduce(
    (sizes, r) =>
      sizes.set(r.report!.winner, (sizes.get(r.report!.winner) || 0) + 1),
    new Map<string, number>(),
  );
  return (
    <article className="panel mt-4">
      <div className="fields">
        {[
          ["Trained models", completed.length],
          ["Active jobs", running.length],
          ["Deployed models", runs.filter((r) => r.active).length],
          ["Predictions", runs.reduce((sum, r) => sum + r.count, 0)],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <h2>{v}</h2>
          </div>
        ))}
      </div>
      <details className="mt-4">
        <summary>Training history</summary>
        {Array.from(byModel.entries()).map(([name, count]) => (
          <div key={name} className="meter">
            <span>{name}</span>
            <div
              style={{
                background: "#827aff",
                width: (100 * count) / completed.length + "%",
              }}
            />
            <span>{count} wins</span>
          </div>
        ))}
        <div className="overflow-auto">
          <table className="text-left w-full">
            <thead>
              <tr>
                <th>Created</th>
                <th>Target</th>
                <th>Model</th>
                <th>Validation</th>
                <th>Predictions</th>
              </tr>
            </thead>
            <tbody>
              {runs.slice(0, 20).map((r) => (
                <tr key={r.id}>
                  <td>{new Date(r.created + "Z").toLocaleDateString()}</td>
                  <td>{r.target}</td>
                  <td>{r.report?.winner ?? r.status}</td>
                  <td>
                    {r.report
                      ? display(r.report.leaderboard[0]?.score) +
                        " " +
                        r.report.metric
                      : "—"}
                  </td>
                  <td>{r.count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </article>
  );
}
export default function Lab({ file, api, active, navigate }: Props) {
  const [visual, show] = useState(false);
  const [step, selectStep] = useState(0);
  const [connected, validate] = useState(true);
  const [scale, setScale] = useState("standard");
  const [runs, setRuns] = useState<Run[]>(),
    [selected, select] = useState(""),
    [busy, wait] = useState(false),
    [error, warn] = useState(""),
    [target, change] = useState(file.columns.at(-1) ?? ""),
    [mode, setMode] = useState("quick");
  const list = runs?.filter((r) => r.version === file.id);
  const current = list?.find((r) => r.id === selected) ?? list?.[0];
  async function reload() {
    setRuns(await api("runs"));
  }
  const streaming =
    current && ["queued", "running"].includes(current.status)
      ? current.id
      : null;
  useEffect(() => {
    if (
      !streaming ||
      process.env.NEXT_PUBLIC_SUPABASE_URL ||
      !window.EventSource
    )
      return;
    const events = new EventSource("/api/runs/" + streaming + "/events");
    events.onmessage = ({ data }) => {
      const next = JSON.parse(data);
      if (!["queued", "running"].includes(next.status)) {
        events.close();
        return;
      }
      setRuns((rows) =>
        rows?.map((row) =>
          row.id === streaming && !row.report
            ? { ...row, progress: next.progress }
            : row,
        ),
      );
    };
    events.onerror = () => events.close();
    return () => events.close();
  }, [streaming]);
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      let delay = 10000;
      try {
        const data: Run[] = await api("runs");
        if (!alive) return;
        setRuns(data);
        if (data.some((r) => ["queued", "running"].includes(r.status)))
          delay = 1100;
      } catch (e) {
        if (alive) warn((e as Error).message);
      }
      if (alive) timer = setTimeout(poll, delay);
    }
    void poll();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [api, active, selected]);
  async function submit(fn: () => Promise<void>) {
    wait(true);
    warn("");
    try {
      await fn();
    } catch (e) {
      warn((e as Error).message);
    } finally {
      wait(false);
    }
  }
  return (
    <div className="lab">
      {error && <p role="alert">{error}</p>}
      {active === 2 ? (
        <>
          <button
            type="button"
            aria-pressed={visual}
            onClick={() => {
              show(!visual);
              validate(true);
              selectStep(0);
            }}
          >
            {visual ? "Use standard form" : "Open visual pipeline"}
          </button>
          {visual && (
            <Pipeline
              stage={step}
              select={selectStep}
              validate={validate}
              target={target}
              mode={mode}
              scale={scale}
              setScale={setScale}
            />
          )}
          <form
            className="panel grid gap-5"
            onSubmit={(e) => {
              e.preventDefault();
              if (visual && !connected) return;
              const data = configuration(
                new FormData(e.currentTarget),
                file.id,
              );
              if (
                (data.exclude as string[]).length >=
                file.columns.length - 1
              ) {
                warn("Keep at least one input column.");
                return;
              }
              submit(async () => {
                const id = await api("runs", data);
                select(id);
                await reload();
                navigate(3);
              });
            }}
          >
            <h3>{visual ? "Pipeline settings" : "Configure experiment"}</h3>
            <div
              className="fields"
              style={
                visual && step !== 0 && step !== 5 ? { display: "none" } : {}
              }
            >
              <label>
                Target column
                <select
                  name="target"
                  value={target}
                  onChange={(e) => change(e.target.value)}
                >
                  {file.columns.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
              </label>
              {option("task", "Problem type", [
                "auto",
                "classification",
                "regression",
              ])}
              <label>
                Training mode
                <select
                  name="mode"
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                >
                  <option value="quick">Quick</option>
                  <option value="balanced">Balanced</option>
                  <option value="advanced">Advanced</option>
                </select>
              </label>
            </div>
            <p>
              Compare candidates using cross-validation. Only the selected
              winner is evaluated on the held-out test set.
            </p>
            <details
              hidden={visual && step !== 1 && step !== 3}
              open={visual && (step === 1 || step === 3)}
            >
              <summary>Feature selection &amp; preprocessing</summary>
              <p>
                Exclude IDs and columns that reveal the answer. All other
                columns will be used as inputs.
              </p>
              <div className="choices max-h-48 overflow-y-auto">
                {file.columns
                  .filter((c) => c !== target)
                  .map((c) => (
                    <label key={c}>
                      <input type="checkbox" name="exclude" value={c} /> {c}
                    </label>
                  ))}
              </div>
              <div className="fields my-4">
                {option("impute", "Fill missing values", [
                  "median",
                  "mean",
                  "most_frequent",
                  "knn",
                  "constant",
                ])}
                <label hidden={visual}>
                  Scale numeric features
                  <select
                    name="scale"
                    value={scale}
                    onChange={(e) => setScale(e.target.value)}
                  >
                    {["standard", "minmax", "robust", "none"].map((v) => (
                      <option key={v}>{v}</option>
                    ))}
                  </select>
                </label>
                {option("encoding", "Encode categories", ["onehot", "ordinal"])}
                {option("selection", "Fold-fitted feature selection", [
                  "none",
                  "pca",
                  "mutual",
                  "rfe",
                  "trees",
                ])}
              </div>
              <label>
                <input type="checkbox" name="balance" /> Balance classes for
                classification
              </label>
            </details>
            <details
              hidden={visual && ![2, 5, 6].includes(step)}
              open={visual || mode === "advanced"}
            >
              <summary>Optimization settings</summary>
              <div className="fields my-4">
                <label>
                  Random seed
                  <input
                    type="number"
                    min={0}
                    max={2147483647}
                    name="seed"
                    defaultValue={42}
                    required
                  />
                </label>
                {option("metric", "Selection metric", [
                  "auto",
                  "accuracy",
                  "f1",
                  "balanced_accuracy",
                  "r2",
                  "neg_mae",
                ])}
                {mode !== "quick" && (
                  <>
                    {option("search", "Search method", [
                      "tpe",
                      "random",
                      "grid",
                    ])}
                    <label>
                      Trials
                      <input
                        key={mode}
                        type="number"
                        min={1}
                        max={20}
                        name="trials"
                        defaultValue={mode === "advanced" ? 8 : 3}
                        required
                      />
                    </label>
                  </>
                )}
                {mode === "quick" && (
                  <input type="hidden" name="trials" value={1} />
                )}
              </div>
              {mode === "advanced" && (
                <>
                  <p>
                    Choose algorithms or leave empty for automatic selection.
                    Naive Bayes requires classification. Lasso, Elastic Net and
                    OLS require regression.
                  </p>
                  <div className="choices">
                    {[
                      "linear",
                      "tree",
                      "forest",
                      "knn",
                      "boost",
                      "svm",
                      "voting",
                      "stacking",
                      "weighted",
                      "extra_trees",
                      "mlp",
                      "naive_bayes",
                      "lasso",
                      "elastic",
                      "ols",
                      "catboost",
                      "xgboost",
                      "lightgbm",
                      "torch",
                    ].map((a) => (
                      <label key={a}>
                        <input type="checkbox" name="algorithms" value={a} />{" "}
                        {a.replaceAll("_", " ")}
                      </label>
                    ))}
                  </div>
                </>
              )}
            </details>
            <button
              disabled={busy || (visual && !connected)}
              className="primary"
            >
              <Play /> Start training
            </button>
          </form>
        </>
      ) : !list ? (
        <p>Loading experiments…</p>
      ) : !current ? (
        <div className="panel">
          <h3>No runs on this version</h3>
          <p>
            Train your first model to unlock comparisons, explanations and
            deployment.
          </p>
          <button className="primary" onClick={() => navigate(2)}>
            Train model <ArrowRight />
          </button>
        </div>
      ) : (
        <>
          <label>
            Experiment
            <select
              value={current.id}
              onChange={(e) => {
                select(e.target.value);
                warn("");
              }}
            >
              {list.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.target} · {r.report?.winner || r.status} ·{" "}
                  {new Date(r.created + "Z").toLocaleString()} ·{" "}
                  {r.id.slice(0, 8)}
                </option>
              ))}
            </select>
          </label>
          {current.report ? (
            <Result
              key={current.id + "-" + active}
              run={current}
              api={api}
              active={active}
              replay={() =>
                submit(async () => {
                  const id = await api("runs", current.config);
                  select(id);
                  await reload();
                  navigate(3);
                })
              }
              navigate={navigate}
              submit={submit}
              reload={reload}
              busy={busy}
            />
          ) : (
            <article className="panel">
              <h3 aria-live="polite">
                {current.status} ·{" "}
                {current.progress?.algorithm || current.target}
              </h3>
              {current.error && <p role="alert">{current.error}</p>}
              {current.progress?.elapsed != null && (
                <p>
                  {display(current.progress.elapsed)} s · CPU{" "}
                  {display(current.progress.cpu)}% ·{" "}
                  {((current.progress.memory ?? 0) / 1048576).toFixed(1)} MiB
                </p>
              )}
              {["queued", "running"].includes(current.status) ? (
                <>
                  <progress
                    className="my-4"
                    aria-label="Training"
                    max={current.progress?.total || 1}
                    value={
                      current.progress?.total
                        ? current.progress?.completed
                        : undefined
                    }
                  />
                  <p>
                    {current.progress?.total
                      ? display(current.progress.completed) +
                        " / " +
                        current.progress.total
                      : "Waiting for results"}{" "}
                    {current.progress?.score != null
                      ? " · Validation " + display(current.progress.score)
                      : ""}
                  </p>
                  <button
                    disabled={busy}
                    onClick={() =>
                      submit(async () => {
                        await api("runs/" + current.id + "/cancel", {});
                        await reload();
                      })
                    }
                  >
                    <Square /> Cancel training
                  </button>
                </>
              ) : (
                <button onClick={() => navigate(2)}>
                  Configure another run
                </button>
              )}
            </article>
          )}
        </>
      )}
    </div>
  );
}

type ResultProps = {
  replay: () => void;
  run: Run;
  api: Api;
  active: number;
  navigate: (i: number) => void;
  busy: boolean;
  reload: () => Promise<void>;
  submit: (fn: () => Promise<void>) => void;
};
function Result({
  replay,
  run,
  api,
  active,
  navigate,
  busy,
  submit,
  reload,
}: ResultProps) {
  const report = run.report!;
  const [secret, reveal] = useState(""),
    [answer, reply] = useState(""),
    [question, ask] = useState("Which features are most important?");
  const path = "runs/" + run.id + "/";
  const max = Math.max(
    0.00001,
    ...(report.importance ?? []).map((i) => Math.abs(i.importance)),
  );
  const example = Object.fromEntries(
    report.schema.map((f) => [f.name, f.example]),
  );
  return (
    <>
      <div className="panel winner">
        <small>
          {run.active ? "Deployed" : "Trained"} · {report.task}
        </small>
        <h2 className="my-3">{report.winner}</h2>
        <p>
          Target {run.target} · Seed {report.seed} · {report.schema.length}{" "}
          input features
        </p>
        <p>
          {report.train_rows} training rows · {report.test_rows} test rows ·{" "}
          {report.folds} folds · {(report.model_bytes / 1024).toFixed(1)} KiB ·{" "}
          {display(report.latency_ms)} ms inference
        </p>
        <div className="choices">
          {[
            "Experiments",
            "Model registry",
            "Playground",
            "Deployment",
            "Forge Copilot",
          ].map((title, i) =>
            i + 3 !== active ? (
              <button key={title} onClick={() => navigate(i + 3)}>
                {title}
              </button>
            ) : null,
          )}
        </div>
      </div>
      {[3, 4].includes(active) && (
        <details className="panel">
          <summary>Configuration &amp; reproducibility</summary>
          <pre>
            {JSON.stringify(
              { configuration: run.config, exclusions: report.excluded },
              null,
              2,
            )}
          </pre>
          <button onClick={replay} disabled={busy}>
            Rerun experiment
          </button>
        </details>
      )}
      {active === 3 && (
        <>
          <article className="panel">
            <h3>Validation leaderboard · {report.metric}</h3>
            <div className="overflow-auto">
              <table>
                <thead>
                  <tr>
                    {[
                      "Algorithm",
                      "Mean score",
                      "Std. dev.",
                      "Seconds",
                      "Parameters",
                    ].map((h) => (
                      <th key={h}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {report.leaderboard.map((m, i) => (
                    <tr key={i}>
                      <td>{m.algorithm}</td>
                      <td>{display(m.score)}</td>
                      <td>{display(m.std)}</td>
                      <td>{display(m.seconds)}</td>
                      <td>{display(m.params)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {!!report.trials?.length && (
              <details>
                <summary>Trial history</summary>
                <pre>{JSON.stringify(report.trials, null, 2)}</pre>
              </details>
            )}
          </article>
          <article className="panel">
            <h3>Held-out test metrics</h3>
            <div className="fields mt-4">
              {Object.entries(report.test).map(([k, v]) => (
                <div key={k}>
                  <small>{k.replaceAll("_", " ")}</small>
                  <div className="font-mono overflow-auto">
                    {Array.isArray(v) && Array.isArray(v[0])
                      ? v.map((row, i) => <div key={i}>{display(row)}</div>)
                      : display(v)}
                  </div>
                </div>
              ))}
            </div>
          </article>
          <Insights key={"insights-" + run.id} id={run.id} api={api} />
          <Fairness key={"fairness-" + run.id} id={run.id} api={api} />
          <article className="panel">
            <h3>Permutation importance</h3>
            <p>
              Score change after shuffling each feature. This measures model
              reliance, not causation.
            </p>
            {report.importance?.map((f) => (
              <div className="meter" key={f.feature} title={f.feature}>
                <span>{f.feature}</span>
                <div
                  style={{
                    width: (Math.abs(f.importance) / max) * 100 + "%",
                    background: f.importance < 0 ? "#f49c72" : "#827aff",
                  }}
                />
                <span>{display(f.importance)}</span>
              </div>
            ))}
          </article>
        </>
      )}
      {[3, 4].includes(active) && (
        <article className="panel">
          <h3>Reports &amp; downloads</h3>
          <div className="choices my-4">
            {[
              ["bundle", "Model bundle", "zip"],
              ["html", "HTML report", "html"],
              ["pdf", "PDF report", "pdf"],
            ].map(([route, title, ext]) => (
              <button
                key={route}
                disabled={busy}
                onClick={() =>
                  submit(async () =>
                    save(
                      await api(path + route, undefined, true),
                      "modelforge-" + run.id + "." + ext,
                    ),
                  )
                }
              >
                <Download />
                {title}
              </button>
            ))}
          </div>
          <details>
            <summary>Input schema</summary>
            <pre>{JSON.stringify(report.schema, null, 2)}</pre>
          </details>
        </article>
      )}
      {active === 5 && <Predict {...{ report, path, api, busy, submit }} />}
      {active === 6 && (
        <article className="panel grid gap-4">
          <h3>
            <Activity /> Request monitoring
          </h3>
          <Rollout key={run.id} api={api} id={run.id} />
          <p>
            {run.count} predictions ·{" "}
            {run.count
              ? display(run.latency) + " ms latency"
              : "No latency recorded"}
          </p>
          <button
            disabled={busy}
            className="primary"
            onClick={() =>
              submit(async () => {
                const r = await api(path + "deploy", { active: !run.active });
                reveal(r.token || "");
                await reload();
              })
            }
          >
            <Rocket />
            {run.active ? "Deactivate model" : "Deploy model"}
          </button>
          {secret && (
            <div role="status">
              Save the API key now. It will disappear when you leave this view.
              <code className="block break-all select-all">{secret}</code>
              <button onClick={() => reveal("")}>Dismiss</button>
            </div>
          )}
          <h3>Integration example</h3>
          <p>
            Set MODEL_KEY to your deployment key, then run this request from a
            terminal.
          </p>
          <pre>
            {'curl "' +
              window.location.origin +
              "/api/v1/models/" +
              run.id +
              '/predict" -H "X-API-Key: $MODEL_KEY" -H "Content-Type: application/json" --data ' +
              "'" +
              JSON.stringify({ records: [example] }).replaceAll("'", "'\\''") +
              "'"}
          </pre>
        </article>
      )}
      {[5, 6].includes(active) && <History api={api} path={path} busy={busy} />}
      {active === 6 && (
        <Drift api={api} path={path} busy={busy} submit={submit} />
      )}
      {active === 7 && (
        <form
          className="panel grid gap-4"
          onSubmit={(e) => {
            e.preventDefault();
            submit(async () =>
              reply((await api(path + "ask", { question })).answer),
            );
          }}
        >
          <h3>Ask about this model</h3>
          <label>
            Question
            <input
              required
              maxLength={500}
              value={question}
              onChange={(e) => ask(e.target.value)}
            />
          </label>
          <button disabled={busy} className="primary">
            <Send />
            Ask
          </button>
          {answer && (
            <p aria-live="polite" className="whitespace-pre-line">
              {answer}
            </p>
          )}
        </form>
      )}
    </>
  );
}

function History({
  api,
  path,
  busy,
}: {
  api: Api;
  path: string;
  busy: boolean;
}) {
  const [rows, set] = useState<
    {
      created: string;
      count: number;
      public: boolean;
      failed: boolean;
      latency: number;
    }[]
  >([]);
  const [error, warn] = useState("");
  useEffect(() => {
    if (busy) return;
    let live = true;
    const refresh = () =>
      api(path + "history")
        .then((r) => {
          if (live) {
            set(r);
            warn("");
          }
        })
        .catch((e) => {
          if (live) warn(e.message);
        });
    void refresh();
    const timer = setInterval(refresh, 10000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [api, path, busy]);
  return (
    <article className="panel">
      <h3>Request history</h3>
      {error ? (
        <p role="alert">{error}</p>
      ) : rows.length ? (
        <>
          <p>
            {rows.filter((r) => r.failed).length} failed in the latest{" "}
            {rows.length} requests.
          </p>
          <div className="overflow-auto">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Source</th>
                  <th>Rows</th>
                  <th>Status</th>
                  <th>Latency</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row, i) => (
                  <tr key={i}>
                    <td>{new Date(row.created + "Z").toLocaleString()}</td>
                    <td>{row.public ? "API" : "Playground"}</td>
                    <td>{row.count}</td>
                    <td>{row.failed ? "Failed" : "Success"}</td>
                    <td>{display(row.latency)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p>No requests recorded.</p>
      )}
    </article>
  );
}
type Signal = {
  feature: string;
  psi: number;
  js: number;
  missing_rate: number;
  baseline_missing_rate: number;
  drift: boolean;
};
function Drift({
  api,
  path,
  busy,
  submit,
}: Pick<ResultProps, "api" | "busy" | "submit"> & { path: string }) {
  const [data, set] = useState<{
    count: number;
    threshold: number;
    warning: string | null;
    retrain: boolean;
    features: Signal[];
    prediction?: Signal;
  }>();
  return (
    <article className="panel">
      <h3>Distribution drift</h3>
      <form
        className="flex gap-3 flex-wrap items-end my-4"
        onSubmit={(e) => {
          e.preventDefault();
          const value = new FormData(e.currentTarget).get("threshold");
          submit(async () => {
            set(undefined);
            set(await api(path + "drift?threshold=" + value));
          });
        }}
      >
        <label>
          Alert threshold
          <input
            type="number"
            name="threshold"
            min="0.01"
            max="1"
            step="0.01"
            defaultValue="0.2"
            required
          />
        </label>
        <button disabled={busy}>Check drift</button>
      </form>
      {data && (
        <>
          <p>
            {data.count} observations · Threshold {data.threshold}
          </p>
          {data.warning && <p>{data.warning}</p>}
          {data.retrain && (
            <p>
              Distribution shift detected. Review recent examples and consider
              retraining before replacing this model.
            </p>
          )}
          <div className="overflow-auto">
            <table>
              <thead>
                <tr>
                  <th>Signal</th>
                  <th>PSI</th>
                  <th>JS</th>
                  <th>Missing</th>
                  <th>Baseline missing</th>
                  <th>Alert</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ...(data.features ?? []),
                  ...(data.prediction ? [data.prediction] : []),
                ].map((s, i) => (
                  <tr key={i}>
                    <td>{s.feature || "Prediction"}</td>
                    <td>{display(s.psi)}</td>
                    <td>{display(s.js)}</td>
                    <td>{display(s.missing_rate)}</td>
                    <td>{display(s.baseline_missing_rate)}</td>
                    <td>{s.drift ? "Yes" : "No"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </article>
  );
}
function Predict({
  report,
  path,
  api,
  busy,
  submit,
}: Pick<ResultProps, "api" | "busy" | "submit"> & {
  report: NonNullable<Run["report"]>;
  path: string;
}) {
  const [results, set] = useState<
    { prediction: unknown; probabilities?: object }[]
  >([]);
  const [explanation, explain] = useState<{
    prediction: unknown;
    method: string;
    contributions: { feature: string; value: number }[];
  }>();
  async function predict(records: object[]) {
    explain(undefined);
    set([]);
    set(await api(path + "predict", { records }));
  }
  return (
    <article className="panel grid gap-4">
      <form
        className="grid gap-4"
        onSubmit={(e) => {
          e.preventDefault();
          const data = new FormData(e.currentTarget);
          const method = (e.nativeEvent as SubmitEvent).submitter?.getAttribute(
            "data-method",
          );
          const record = Object.fromEntries(
            report.schema.map((f, i) => {
              const v = data.get("field" + i);
              return [
                f.name,
                v === "" ? null : f.type === "number" ? Number(v) : v,
              ];
            }),
          );
          submit(async () => {
            if (!method) return predict([record]);
            set([]);
            explain(undefined);
            explain(await api(path + "explain", { record, method }));
          });
        }}
      >
        <h3>Try a prediction</h3>
        <div className="fields">
          {report.schema.map((f, i) => (
            <label key={i}>
              {f.name}
              <input
                type={f.type === "number" ? "number" : "text"}
                step="any"
                name={"field" + i}
                defaultValue={f.example ?? ""}
              />
            </label>
          ))}
        </div>
        <button className="primary" disabled={busy}>
          Predict
        </button>
        <div className="choices">
          {["shap", "lime"].map((m) => (
            <button key={m} data-method={m} disabled={busy}>
              Explain with {m.toUpperCase()}
            </button>
          ))}
        </div>
      </form>
      {explanation && (
        <div>
          <h3>
            {explanation.method} · Prediction {display(explanation.prediction)}
          </h3>
          <p>
            Contributions explain this prediction, without implying causation.
          </p>
          {explanation.contributions.map((item, i) => (
            <div key={i} className="meter">
              <span title={item.feature}>{item.feature}</span>
              <div
                style={{
                  width:
                    (100 * Math.abs(item.value)) /
                      Math.max(
                        0.000001,
                        ...explanation.contributions.map((c) =>
                          Math.abs(c.value),
                        ),
                      ) +
                    "%",
                  background: item.value < 0 ? "#f49c72" : "#827aff",
                }}
              />
              <span>{display(item.value)}</span>
            </div>
          ))}
        </div>
      )}
      <details>
        <summary>Batch CSV predictions</summary>
        <p>Use the exact feature names above as column headers.</p>
        <input
          aria-label="Prediction CSV"
          type="file"
          accept=".csv"
          disabled={busy}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file)
              submit(async () => {
                if (file.size > 1000000)
                  throw Error("Choose a CSV smaller than 1 MB.");
                await predict(parseBatch(await file.text(), report.schema));
              });
          }}
        />
      </details>
      {!!results.length && (
        <>
          <h3>Predictions · {results.length}</h3>
          <pre aria-live="polite">{JSON.stringify(results, null, 2)}</pre>
          <button
            onClick={() =>
              save(
                new Blob(
                  [
                    Papa.unparse(
                      results.map((r) => ({
                        prediction: r.prediction,
                        probabilities: JSON.stringify(r.probabilities),
                      })),
                      { escapeFormulae: true },
                    ),
                  ],
                  { type: "text/csv" },
                ),
                "predictions.csv",
              )
            }
          >
            <Download />
            Download predictions
          </button>
        </>
      )}
    </article>
  );
}
