import { useState } from "react";

import type {Api} from "./page";
type Props = { id: string; api: Api };
type Choices = { columns: string[]; classes: string[] };
type Result = {
  included: boolean;
  groups: ({ group: string | null; n: number } & Record<
    string,
    string | number | null
  >)[];
  warnings: string[];
  gaps: Record<string, number | null>;
  positive: string | null;
};
const labels: Record<string, string> = {
  accuracy: "Accuracy",
  selection: "Selection",
  tpr: "True positive rate",
  fpr: "False positive rate",
  mae: "MAE",
  bias: "Mean signed error",
};

export default function Fairness({ id, api }: Props) {
  const [choices, setChoices] = useState<Choices>(),
    [result, setResult] = useState<Result>(),
    [busy, working] = useState(false),
    [error, warn] = useState("");
  const path = "runs/" + id + "/fairness";
  async function load(fields?: FormData) {
    working(true);
    warn("");
    setResult(undefined);
    try {
      if (fields) {
        const query = new URLSearchParams();
        fields.forEach((value, name) => query.set(name, String(value)));
        setResult(await api(path + "?" + query));
      } else setChoices(await api(path));
    } catch (err) {
      warn((err as Error).message);
    } finally {
      working(false);
    }
  }
  function show(x: number | string | null) {
    return typeof x === "number"
      ? result?.positive != null
        ? (x * 100).toFixed(1) + "%"
        : x.toPrecision(4)
      : "—";
  }
  return (
    <details
      onToggle={(e) => {
        if (e.currentTarget.open && !choices && !busy) void load();
      }}
    >
      <summary>Subgroup fairness · held-out test set</summary>
      <p>
        Choose a categorical attribute with up to 30 groups. Even attributes
        excluded from training are available here.
      </p>
      {choices && (
        <form
          className="grid gap-3"
          onChange={() => setResult(undefined)}
          onSubmit={(e) => {
            e.preventDefault();
            void load(new FormData(e.currentTarget));
          }}
        >
          <label>
            Group by
            <select name="column" required>
              {choices.columns.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </label>
          {choices.classes.length > 0 && (
            <label>
              Outcome treated as positive
              <select name="positive" defaultValue={choices.classes.at(-1)}>
                {choices.classes.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            </label>
          )}
          <button disabled={busy}>Compare groups</button>
        </form>
      )}
      {busy && <p role="status">Analyzing…</p>}
      {error && <p role="alert">{error}</p>}
      {result && (
        <>
          <p>
            This attribute was{" "}
            {result.included ? "included in" : "excluded from"} training.
            Observed differences do not establish discrimination or causality.
          </p>
          {result.warnings.map((w) => (
            <p key={w} className="font-semibold">
              {w}
            </p>
          ))}
          <div className="overflow-x-auto">
            <table>
              <thead>
                <tr>
                  <th>Group</th>
                  <th>Rows</th>
                  {result.positive != null && <th>Positives</th>}
                  {Object.keys(result.gaps).map((m) => (
                    <th key={m}>{labels[m]}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.groups.map((g, i) => (
                  <tr key={i}>
                    <th>{g.group ?? "Missing"}</th>
                    <td>{g.n}</td>
                    {result.positive != null && <td>{g.positives}</td>}
                    {Object.keys(result.gaps).map((m) => (
                      <td key={m}>{show(g[m])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
              <tfoot>
                <tr>
                  <th colSpan={result.positive != null ? 3 : 2}>Max − min</th>
                  {Object.entries(result.gaps).map(([m, x]) => (
                    <td key={m}>{show(x)}</td>
                  ))}
                </tr>
              </tfoot>
            </table>
          </div>
          <p>
            {result.positive != null
              ? "Selection is the share predicted positive. Rates use one-vs-rest labels. Gaps are absolute differences between defined rates."
              : "MAE measures absolute error. Positive signed errors indicate overprediction."}
          </p>
        </>
      )}
    </details>
  );
}
