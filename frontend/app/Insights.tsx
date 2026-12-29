"use client";
import { useState } from "react";
type Data = {
  score: number;
  components: Record<string, number>;
  seconds: number;
  latency: number;
  memory: number | null;
  bytes: number;
  tracking?: Record<string, unknown>;
};
export default function Insights({
  id,
  api,
}: {
  id: string;
  api: import("./page").Api;
}) {
  const [data, set] = useState<Data>(),
    [error, fail] = useState(""),
    [price, rate] = useState(""),
    [volume, count] = useState("10000");
  return (
    <details
      onToggle={(e) => {
        if (e.currentTarget.open && !data)
          api("runs/" + id + "/insights")
            .then(set)
            .catch((e) => fail(e.message));
      }}
    >
      <summary>Health & compute estimates</summary>
      {error && <p role="alert">{error}</p>}
      {data && (
        <>
          <h3>Model health · {data.score} / 100</h3>
          {Object.entries(data.components).map(([key, val]) => (
            <p key={key}>
              {key} <progress max={100} value={val} /> {val}
            </p>
          ))}
          <p>
            Equal average of available indicators. A heuristic, not a measure of
            production accuracy. See docs/MAP.md for formulas.
          </p>
          <p>
            Search time {data.seconds.toFixed(2)} s · Model{" "}
            {(data.bytes / 1024).toFixed(1)} KiB ·{" "}
            {data.memory
              ? Math.round(data.memory / 1048576) +
                " MiB worker memory at last trial"
              : "Memory unavailable"}
          </p>
          <label>
            Compute price (USD per hour)
            <input
              type="number"
              min="0"
              step="any"
              value={price}
              onChange={(e) => rate(e.target.value)}
            />
          </label>
          <label>
            Predictions per month
            <input
              type="number"
              min="0"
              value={volume}
              onChange={(e) => count(e.target.value)}
            />
          </label>
          {price && volume && Number(price) >= 0 && Number(volume) >= 0 && (
            <p>
              Search cost ${((Number(price) * data.seconds) / 3600).toFixed(6)}{" "}
              · Monthly inference $
              {(
                (Number(price) * Number(volume) * data.latency) /
                3600000
              ).toFixed(6)}
            </p>
          )}
          <p>
            Estimates assume metered compute with linear batch throughput.
            Excludes idle time, final refit, storage, API overhead and
            networking.
          </p>
          {data.tracking && <pre>{JSON.stringify(data.tracking, null, 2)}</pre>}
        </>
      )}
    </details>
  );
}
