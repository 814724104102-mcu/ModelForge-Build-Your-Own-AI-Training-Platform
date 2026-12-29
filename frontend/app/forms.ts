import Papa from "papaparse";
export function configuration(form: FormData, version: string) {
  const fields = Object.fromEntries(form);
  const options: Record<string, unknown> = {
    version,
    ...fields,
    seed: Number(fields.seed),
    trials: Number(fields.trials),
    balance: form.has("balance"),
    exclude: form.getAll("exclude"),
  };
  if (fields.metric === "auto") delete options.metric;
  if (form.has("algorithms")) options.algorithms = form.getAll("algorithms");
  return options;
}

export function parseBatch(
  csv: string,
  fields: { name: string; type: string }[],
) {
  const parsed = Papa.parse<Record<string, string>>(csv, {
    header: true,
    skipEmptyLines: true,
  });
  if (
    parsed.errors.length ||
    parsed.meta.fields?.length !== fields.length ||
    !fields.every((f) => parsed.meta.fields?.includes(f.name))
  )
    throw Error("CSV columns must match the model schema.");
  if (parsed.data.length < 1 || parsed.data.length > 1000)
    throw Error("Provide 1–1,000 data rows.");
  return parsed.data.map((row, i) =>
    Object.fromEntries(
      fields.map((f) => {
        const raw = row[f.name];
        if (raw === "") return [f.name, null];
        if (f.type !== "number") return [f.name, raw];
        if (!raw.trim() || !Number.isFinite(Number(raw)))
          throw Error(
            "Invalid number in " + f.name + " at data row " + (i + 1),
          );
        return [f.name, Number(raw)];
      }),
    ),
  );
}
