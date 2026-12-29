"use client";
import { useState, useEffect } from "react";
import { BarChart3, FlaskConical, Plus } from "lucide-react";
type Props = {
  id: string;
  api: import("./page").Api;
  refresh: () => Promise<void>;
};
type Row = (string | null | number | boolean)[];
type Field = {
  name: string;
  kind: string;
  dtype: string;
  missing: number;
  unique: number;
  flags: string[];
  stats: Record<string, string | number | null>;
};
type Quality = {
  score: number;
  duplicates: number;
  missing: number;
  constant: number;
  rows: number;
  width: number;
};
type Profile = {
  fields: Field[];
  quality: Quality;
  labels: string[];
  corr: (number | null)[][];
  hist: [string, number][];
  pairs: [number, number][];
  matches: number;
  rows: Row[];
};
type Change = {
  before: Quality;
  after: Quality;
  columns: string[];
  rows: Row[];
};
const samples = {
  iris: "Iris flowers",
  wine: "Wine",
  churn: "Customer churn · synthetic",
  housing: "House prices · synthetic",
  students: "Student scores · synthetic",
  demand: "Daily demand · synthetic",
};
const ops = {
  deduplicate: "Remove duplicate rows",
  drop_missing: "Drop rows missing this field",
  drop_column: "Remove column",
  trim: "Trim whitespace",
  fill: "Fill missing with a constant",
  numeric: "Convert to numeric",
  year: "Extract year (UTC)",
  month: "Extract month (UTC)",
  log1p: "Add log(1 + x)",
  square: "Add x²",
  product: "Multiply by second column",
};

export function Samples({ id, api, refresh }: Props) {
  const [sample, setSample] = useState("iris"),
    [busy, wait] = useState(false),
    [message, say] = useState("");
  return (
    <div className="grid sm:grid-cols-[1fr_auto] gap-2">
      <select
        aria-label="Sample dataset"
        value={sample}
        onChange={(e) => {
          setSample(e.target.value);
          say("");
        }}
      >
        {Object.entries(samples).map(([k, v]) => (
          <option key={k} value={k}>
            {v}
          </option>
        ))}
      </select>
      <button
        disabled={busy}
        onClick={async () => {
          wait(true);
          say("");
          try {
            await api("projects/" + id + "/samples/" + sample, {});
            await refresh();
            say("Added to this project.");
          } catch (e) {
            say((e as Error).message);
          } finally {
            wait(false);
          }
        }}
      >
        <Plus size={16} />
        Add sample
      </button>
      {message && <span role="status">{message}</span>}
    </div>
  );
}
function table(cols: string[], rows: Row[]) {
  return (
    <div className="overflow-auto max-h-72">
      <table className="text-xs whitespace-nowrap text-left w-full">
        <thead>
          <tr>
            {cols.map((c, i) => (
              <th key={i} className="p-2">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="odd:bg-indigo-400/10">
              {r.map((v, j) => (
                <td key={j} className="p-2 max-w-52 truncate" title={String(v)}>
                  {v == null ? (
                    <span className="text-amber-500">Missing</span>
                  ) : (
                    String(v)
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function scatter(data: [number, number][]) {
  const xs = data.map((p) => p[0]),
    ys = data.map((p) => p[1]);
  const minX = Math.min(...xs),
    minY = Math.min(...ys);
  const dx = Math.max(...xs) - minX || 1,
    dy = Math.max(...ys) - minY || 1;
  return (
    <svg
      viewBox="0 0 400 170"
      className="max-h-56 w-full"
      role="img"
      aria-label="Scatter plot of selected features"
    >
      <path d="M12 6V156H394" stroke="currentColor" fill="none" />
      {data.map(([x, y], i) => (
        <circle
          key={i}
          cx={12 + (375 * (x - minX)) / dx}
          cy={156 - (145 * (y - minY)) / dy}
          r="3"
          fill="#818cf8"
          opacity=".7"
        >
          <title>
            {x}, {y}
          </title>
        </circle>
      ))}
    </svg>
  );
}
export default function Studio(props: Props) {
  const [open, toggle] = useState(false);
  const [busy, wait] = useState(false),
    [error, warn] = useState("");
  return (
    <div className="min-w-0 my-3">
      <button aria-expanded={open} onClick={() => toggle(!open)}>
        <BarChart3 size={16} />
        {open ? "Close data studio" : "Explore & prepare"}
      </button>
      {open && <Explorer key={props.id} {...props} />}
      {open && (
        <button
          className="mt-6 text-red-400"
          disabled={busy}
          onClick={async () => {
            if (
              !confirm(
                "Permanently delete this dataset version? This cannot be undone.",
              )
            )
              return;
            wait(true);
            warn("");
            try {
              await props.api("files/" + props.id + "/delete", {});
              await props.refresh();
            } catch (e) {
              warn((e as Error).message);
            } finally {
              wait(false);
            }
          }}
        >
          Delete this version
        </button>
      )}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
type AnalysisResult = {
  note: string;
  metrics: Record<string, number>;
  columns: string[];
  rows: Row[];
};
const methods = {
  kmeans: "K-Means",
  hierarchical: "Hierarchical · Ward",
  gmm: "Gaussian mixture",
  dbscan: "DBSCAN",
  isolation: "Isolation Forest",
  forecast: "Time-series forecast",
};
function Analysis({
  base,
  api,
  fields,
}: {
  base: string;
  api: Props["api"];
  fields: Field[];
}) {
  const [method, choose] = useState("kmeans"),
    [result, show] = useState<AnalysisResult>(),
    [busy, wait] = useState(false),
    [error, warn] = useState("");
  const numeric = fields.filter((f) => f.kind === "numeric");
  return (
    <details>
      <summary>Clustering, anomalies &amp; forecasting</summary>
      <form
        className="grid gap-4 mt-4"
        onChange={() => {
          show(undefined);
          warn("");
        }}
        onSubmit={async (e) => {
          e.preventDefault();
          const form = new FormData(e.currentTarget);
          wait(true);
          warn("");
          show(undefined);
          try {
            show(
              await api(base + "/analysis", {
                ...Object.fromEntries(form),
                method,
                features: form.getAll("features"),
              }),
            );
          } catch (e) {
            warn((e as Error).message);
          } finally {
            wait(false);
          }
        }}
      >
        <label>
          Analysis
          <select
            value={method}
            onChange={(e) => choose(e.target.value)}
            disabled={busy}
          >
            {Object.entries(methods).map(([name, label]) => (
              <option key={name} value={name}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <fieldset className="grid gap-3" disabled={busy}>
          {method === "forecast" ? (
            <>
              <p>
                Use 15–25,000 regularly spaced observations. Dates must be
                unique.
              </p>
              <label>
                Date
                <select
                  name="date"
                  required
                  defaultValue={fields.find((f) => f.kind === "date")?.name}
                >
                  {fields.map((f) => (
                    <option key={f.name}>{f.name}</option>
                  ))}
                </select>
              </label>
              <label>
                Numeric target
                <select name="target" required>
                  {numeric.map((f) => (
                    <option key={f.name}>{f.name}</option>
                  ))}
                </select>
              </label>
              <label>
                Future periods
                <input
                  type="number"
                  name="horizon"
                  min={1}
                  max={90}
                  defaultValue={7}
                  required
                />
              </label>
            </>
          ) : (
            <>
              <label>
                Numeric features · select up to 32
                <select
                  name="features"
                  multiple
                  size={Math.min(6, Math.max(2, numeric.length))}
                  required
                  defaultValue={numeric.slice(0, 4).map((f) => f.name)}
                >
                  {numeric.map((f) => (
                    <option key={f.name}>{f.name}</option>
                  ))}
                </select>
              </label>
              <p>
                Use 5–2,000 rows. Exclude IDs and target columns. Hold Ctrl or ⌘
                to select multiple features.
              </p>
              {method === "dbscan" ? (
                <label>
                  Neighborhood radius
                  <input
                    name="epsilon"
                    type="number"
                    step="any"
                    min={0.0001}
                    max={100}
                    defaultValue={0.5}
                    required
                  />
                </label>
              ) : (
                method !== "isolation" && (
                  <label>
                    Clusters
                    <input
                      name="groups"
                      type="number"
                      min={2}
                      max={20}
                      defaultValue={3}
                      required
                    />
                  </label>
                )
              )}
            </>
          )}
        </fieldset>
        <button disabled={busy}>{busy ? "Analyzing…" : "Run analysis"}</button>
      </form>
      {error && <p role="alert">{error}</p>}
      {result && (
        <div className="grid grid-cols-1 gap-2">
          <p>{result.note}</p>
          {table(Object.keys(result.metrics), [
            Object.values(result.metrics).map((n) => Number(n.toPrecision(6))),
          ])}
          {table(result.columns, result.rows)}
          <button
            onClick={() => {
              const a = document.createElement("a");
              a.href = URL.createObjectURL(
                new Blob([JSON.stringify(result, null, 2)], {
                  type: "application/json",
                }),
              );
              a.download = method + ".json";
              a.click();
              setTimeout(() => URL.revokeObjectURL(a.href), 1000);
            }}
          >
            Download analysis JSON
          </button>
        </div>
      )}
    </details>
  );
}

function Explorer({ id, api, refresh }: Props) {
  const base = "files/" + id;
  const [data, show] = useState<Profile>(),
    [error, warn] = useState(""),
    [column, choose] = useState(""),
    [other, pair] = useState(""),
    [page, go] = useState(0),
    [query, search] = useState(""),
    [op, select] = useState("deduplicate"),
    [value, fill] = useState(""),
    [result, preview] = useState<Change>(),
    [busy, wait] = useState(false),
    [saved, say] = useState(false);
  useEffect(() => {
    let active = true;
    api(
      base +
        "/profile?" +
        new URLSearchParams({ column, other, page: String(page), q: query }),
    )
      .then((p) => {
        if (active) {
          warn("");
          show(p);
        }
      })
      .catch((e) => {
        if (active) warn(e.message);
      });
    return () => {
      active = false;
    };
  }, [api, base, column, other, page, query]);
  if (!data) return <p>{error || "Profiling dataset…"}</p>;
  const cols = data.fields.map((f) => f.name),
    field = data.fields.find((f) => f.name === column) || data.fields[0],
    quality = data.quality;
  function clear() {
    preview(undefined);
    say(false);
    warn("");
  }
  async function transform(commit: boolean) {
    wait(true);
    warn("");
    try {
      const r = await api(base + "/transform", {
        op,
        column: field.name,
        other,
        value,
        commit,
      });
      if (commit) {
        await refresh();
        say(true);
        preview(undefined);
      } else preview(r);
    } catch (e) {
      warn((e as Error).message);
    } finally {
      wait(false);
    }
  }
  return (
    <div className="grid grid-cols-1 gap-4 pt-4">
      <strong>
        Quality {quality.score}/100 · {quality.missing} missing cells ·{" "}
        {quality.duplicates} duplicate rows · {quality.constant} constant fields
      </strong>
      <p className="text-xs">
        Start at 100. Subtract 50 × missing cell fraction, 30 × duplicate row
        fraction and 20 × constant or empty column fraction.
      </p>
      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          search(String(new FormData(e.currentTarget).get("search")));
          go(0);
        }}
      >
        <input
          name="search"
          placeholder="Find a value"
          aria-label="Find a value"
          maxLength={150}
        />
        <button>Search</button>
      </form>
      {table(cols, data.rows)}
      <div className="flex flex-wrap items-center gap-3">
        <button disabled={!page} onClick={() => go(page - 1)}>
          Previous
        </button>
        Page {page + 1} · {data.matches} matches
        <button
          disabled={(page + 1) * 10 >= data.matches}
          onClick={() => go(page + 1)}
        >
          Next
        </button>
      </div>
      <details>
        <summary>Column statistics and warnings</summary>
        {table(
          ["Column", "Type", "Storage", "Missing", "Unique", "Review"],
          data.fields.map((f) => [
            f.name,
            f.kind,
            f.dtype,
            f.missing,
            f.unique,
            f.flags.join(", "),
          ]),
        )}
      </details>
      <div className="grid sm:grid-cols-2 gap-3">
        <label>
          Feature
          <select
            disabled={busy}
            value={field.name}
            onChange={(e) => {
              choose(e.target.value);
              clear();
            }}
          >
            {cols.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
        <label>
          Second column / potential target
          <select
            disabled={busy}
            value={other}
            onChange={(e) => {
              pair(e.target.value);
              clear();
            }}
          >
            <option value="">None</option>
            {cols.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
      </div>
      {table(Object.keys(field.stats), [
        Object.values(field.stats).map((v) =>
          typeof v === "number" ? Number(v.toPrecision(5)) : v,
        ),
      ])}
      <small>Distribution · up to 12 bins or top values</small>
      {data.hist.map(([name, n], i) => (
        <div
          key={i}
          className="grid grid-cols-[32%_1fr_auto] items-center gap-2 text-xs"
          title={name + " · " + n}
        >
          <span className="truncate">{name}</span>
          <div
            className="h-2 rounded bg-indigo-400"
            style={{
              width: (100 * n) / Math.max(...data.hist.map((x) => x[1])) + "%",
            }}
          />
          {n}
        </div>
      ))}
      {data.pairs.length > 0 && (
        <div>
          <small>
            {field.name} × {other} · first {data.pairs.length} pairs
          </small>
          {scatter(data.pairs)}
        </div>
      )}
      {data.labels.length > 1 && (
        <details>
          <summary>Pearson correlations · first 20 numeric fields</summary>
          <div className="overflow-x-auto">
            <table className="text-xs">
              <thead>
                <tr>
                  <th />
                  {data.labels.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.corr.map((r, i) => (
                  <tr key={i}>
                    <th>{data.labels[i]}</th>
                    {r.map((v, j) => (
                      <td
                        className="p-2"
                        key={j}
                        title={data.labels[i] + " × " + data.labels[j]}
                        style={{
                          backgroundColor:
                            v === null
                              ? "transparent"
                              : "rgba(" +
                                (v < 0 ? "236,108,86" : "92,138,248") +
                                "," +
                                Math.abs(v) * 0.7 +
                                ")",
                        }}
                      >
                        {v?.toFixed(2) ?? "–"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
      <Analysis base={base} api={api} fields={data.fields} />
      <strong className="flex gap-2">
        <FlaskConical size={18} />
        Prepare a new version
      </strong>
      <p>
        Changes use the selected feature. Avoid deriving inputs from the target.
        Learned preprocessing belongs in training folds.
      </p>
      <select
        disabled={busy}
        aria-label="Transformation"
        value={op}
        onChange={(e) => {
          select(e.target.value);
          clear();
        }}
      >
        {Object.entries(ops).map(([k, v]) => (
          <option key={k} value={k}>
            {v}
          </option>
        ))}
      </select>
      {op === "fill" && (
        <input
          disabled={busy}
          placeholder="Constant replacement"
          aria-label="Constant replacement"
          value={value}
          onChange={(e) => {
            fill(e.target.value);
            clear();
          }}
        />
      )}
      <button disabled={busy} onClick={() => transform(false)}>
        Preview changes
      </button>
      {result && (
        <>
          {table(
            ["Version", "Rows", "Columns", "Missing", "Quality"],
            [result.before, result.after].map((v, i) => [
              i ? "Proposed" : "Source",
              v.rows,
              v.width,
              v.missing,
              v.score,
            ]),
          )}
          {table(result.columns, result.rows)}
          <button
            className="primary"
            disabled={busy}
            onClick={() => transform(true)}
          >
            Save as new CSV version
          </button>
        </>
      )}
      {saved && <p role="status">Saved in this project. Original preserved.</p>}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
