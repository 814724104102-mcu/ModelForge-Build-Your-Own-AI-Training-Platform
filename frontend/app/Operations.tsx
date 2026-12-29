"use client";
import { useState } from "react";
import type { Api } from "./page";

type TeamData = {
  workspace: string;
  members: { project: string; workspace: string; role: string }[];
  shared: {
    id: string;
    name: string;
    role: string;
    models: {
      id: string;
      winner: string;
      metric: string;
      validation: number;
      features: string[];
    }[];
  }[];
};
export function Team({ api, id }: { api: Api; id?: string }) {
  const [data, set] = useState<TeamData>(),
    [message, tell] = useState("");
  async function reload() {
    set(await api("team"));
  }
  async function act(fn: () => Promise<void>) {
    tell("");
    try {
      await fn();
    } catch (e) {
      tell((e as Error).message);
    }
  }
  async function share(workspace: string, role: string) {
    await api("projects/" + id + "/members", { workspace, role });
    await reload();
  }
  return (
    <details
      className="panel"
      onToggle={(e) => {
        if (e.currentTarget.open) void act(reload);
      }}
    >
      <summary>Project access & shared models</summary>
      {data && (
        <>
          <p>
            Your workspace ID <code>{data.workspace}</code>
          </p>
          {id && (
            <>
              <p>
                Grant access to the selected project. Viewers see validation
                scores. Reviewers can also send prediction requests. Only share
                with trusted workspace IDs.
              </p>
              <form
                className="grid gap-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  const f = new FormData(e.currentTarget);
                  void act(() =>
                    share(String(f.get("workspace")), String(f.get("role"))),
                  );
                }}
              >
                <input
                  name="workspace"
                  aria-label="Member workspace ID"
                  placeholder="Member workspace ID"
                  required
                />
                <select name="role" aria-label="Member role">
                  <option value="viewer">Viewer</option>
                  <option value="reviewer">Reviewer</option>
                </select>
                <button>Grant or update access</button>
              </form>
              {data.members
                .filter((m) => m.project === id)
                .map((m) => (
                  <div key={m.workspace}>
                    <p>
                      {m.workspace} · {m.role}
                    </p>
                    <button
                      onClick={() => act(() => share(m.workspace, "remove"))}
                    >
                      Remove access
                    </button>
                  </div>
                ))}
            </>
          )}
          <h3>Shared with you</h3>
          {!data.shared.length && <p>No shared projects yet.</p>}
          {data.shared.map((p) => (
            <article key={p.id}>
              <h4>
                {p.name} · {p.role}
              </h4>
              {p.models.map((m) => (
                <div key={m.id}>
                  <p>
                    {m.winner} · {m.metric} {m.validation.toFixed(4)} ·{" "}
                    {m.id.slice(0, 8)}
                  </p>
                  {!!m.features.length && (
                    <form
                      onSubmit={(e) => {
                        e.preventDefault();
                        const f = new FormData(e.currentTarget);
                        void act(async () =>
                          tell(
                            JSON.stringify(
                              await api("shared/" + m.id + "/predict", {
                                records: [JSON.parse(String(f.get("record")))],
                              }),
                            ),
                          ),
                        );
                      }}
                    >
                      <textarea
                        aria-label="Prediction JSON"
                        className="w-full bg-transparent border"
                        name="record"
                        defaultValue={JSON.stringify(
                          Object.fromEntries(m.features.map((k) => [k, null])),
                        )}
                      />
                      <button>Predict with shared model</button>
                    </form>
                  )}
                </div>
              ))}
            </article>
          ))}
        </>
      )}
      <p aria-live="polite">{message}</p>
    </details>
  );
}

type Releases = {
  history: { model: string; number: number; created: string }[];
  models: { id: string; winner: string }[];
};
type Performance = {
  metric: string;
  labeled: number;
  observed: number | null;
  held_out: number;
  degradation: number | null;
};
export function Rollout({ id, api }: { id: string; api: Api }) {
  const [info, set] = useState<Releases>(),
    [stats, show] = useState<Performance>(),
    [error, warn] = useState("");
  const path = "runs/" + id + "/";
  async function reload() {
    set(await api(path + "releases"));
    show(await api(path + "performance"));
  }
  async function perform(action?: () => Promise<unknown>) {
    warn("");
    try {
      if (action) await action();
      await reload();
    } catch (e) {
      warn((e as Error).message);
    }
  }
  const latest = info?.history[0];
  return (
    <details
      onToggle={(e) => {
        if (e.currentTarget.open) void perform();
      }}
    >
      <summary>Version routing & verified outcomes</summary>
      {info && (
        <>
          <p>
            Endpoint {id} serves {latest?.model ?? id} when active. Switch to a
            compatible run trained on the same dataset version. The URL and
            deployment key stay the same.
          </p>
          {info.models.map((m) => (
            <button
              key={m.id}
              disabled={m.id === (latest?.model ?? id)}
              onClick={() => {
                if (confirm("Switch this endpoint to " + m.id + "?"))
                  void perform(() =>
                    api(path + "releases", {
                      model: m.id,
                      revision: latest?.number ?? 0,
                    }),
                  );
              }}
            >
              Route to {m.winner} · {m.id.slice(0, 8)}
            </button>
          ))}
          {info.history.map((h) => (
            <p key={h.number}>
              Revision {h.number} · {h.model} · {h.created}
            </p>
          ))}
        </>
      )}
      {stats && (
        <>
          <h3>Outcomes for this trained version</h3>
          <p>
            Use the X-Prediction-ID from a single deployed prediction. Submit
            feedback under its X-Model-Version. Labels cannot be edited.
          </p>
          <p>
            {stats.observed === null
              ? "No verified labels yet."
              : stats.labeled +
                " labeled · " +
                stats.metric +
                " " +
                stats.observed.toFixed(4) +
                " · degradation vs holdout " +
                stats.degradation?.toFixed(4)}
          </p>
          <form
            className="grid gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              const f = new FormData(e.currentTarget);
              void perform(() =>
                api(
                  path +
                    "feedback/" +
                    encodeURIComponent(String(f.get("prediction"))),
                  { label: f.get("label") },
                ),
              );
            }}
          >
            <input
              required
              name="prediction"
              aria-label="Prediction ID"
              placeholder="Prediction ID"
            />
            <input
              required
              name="label"
              aria-label="Observed label"
              placeholder="Observed label"
            />
            <button>Record outcome</button>
          </form>
        </>
      )}
      <p role="alert">{error}</p>
    </details>
  );
}
