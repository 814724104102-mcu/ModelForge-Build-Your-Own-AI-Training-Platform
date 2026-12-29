"use client";
import { useState, useEffect } from "react";
import {
  LayoutDashboard,
  ScanSearch,
  SlidersHorizontal,
  ChartNoAxesCombined,
  Rocket,
  Sparkles,
  SquareTerminal,
  PanelLeft,
  Boxes,
  ArrowRight,
  Folder,
  Database,
  HardDrive,
  UploadCloud,
  Download,
  SunMoon,
  LogOut,
  Plus,
} from "lucide-react";
import { createClient } from "@supabase/supabase-js";
import Studio, { Samples } from "./Studio";
import Lab, { OverviewMetrics } from "./Lab";
import { Team } from "./Operations";
const tabs = [
  ["Overview", LayoutDashboard],
  ["Data studio", ScanSearch],
  ["Train model", SlidersHorizontal],
  ["Experiments", ChartNoAxesCombined],
  ["Model registry", Boxes],
  ["Playground", SquareTerminal],
  ["Deployment", Rocket],
  ["Forge Copilot", Sparkles],
] as const;
const provider = process.env.NEXT_PUBLIC_SUPABASE_URL;
const cloud = provider
  ? createClient(provider, process.env.NEXT_PUBLIC_SUPABASE_KEY!)
  : null;
// The SDK can process an email callback before React hydrates the page.
let pendingRecovery = false;
if (typeof window !== "undefined")
  cloud?.auth.onAuthStateChange((event) => {
    if (event === "PASSWORD_RECOVERY") pendingRecovery = true;
    if (event === "SIGNED_OUT") pendingRecovery = false;
  });
type Home = {
  profile: string;
  keys: { name: string; id: string }[];
  activity: { action: string; created: string }[];
  projects: { name: string; id: string }[];
  files: {
    name: string;
    id: string;
    project: string;
    columns: string[];
    rows: number;
    size: number;
    created: string;
  }[];
};
export type Api = typeof api;
async function api(path: string, body?: object, download = false) {
  const token = (await cloud?.auth.getSession())?.data.session?.access_token;
  const headers = new Headers();
  if (token) headers.set("Authorization", "Bearer " + token);
  if (body && !(body instanceof FormData))
    headers.set("Content-Type", "application/json");
  const r = await fetch("/api/" + path, {
    headers,
    method: body ? "POST" : "GET",
    body: body instanceof FormData ? body : JSON.stringify(body),
  });
  if (r.status === 401 && path === "home") return null;
  if (!r.ok) {
    const message = (await r.json().catch(() => ({}))).detail;
    throw Error(
      typeof message === "string"
        ? message
        : "Request failed (" + r.status + "). Check your input.",
    );
  }
  return download ? r.blob() : r.json();
}
export default function Page() {
  const [home, set] = useState<Home | null>(),
    [register, toggle] = useState(true),
    [selected, pick] = useState(""),
    [error, warn] = useState(""),
    [busy, wait] = useState(false),
    [light, theme] = useState(false),
    [query, search] = useState("");
  async function run(fn: () => Promise<void>) {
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
  async function refresh() {
    set(await api("home"));
  }
  const [changingPassword, setChangingPassword] = useState(false);
  const [requestLink, setRequestLink] = useState(false);
  const [secret, reveal] = useState("");
  useEffect(() => {
    let active = true;
    const subscription = cloud?.auth.onAuthStateChange((event) => {
      if (
        event === "PASSWORD_RECOVERY" ||
        (event === "INITIAL_SESSION" && pendingRecovery)
      ) {
        active = false;
        setChangingPassword(true);
        set(null);
        reveal("");
      } else if (event === "SIGNED_OUT") {
        active = false;
        setChangingPassword(false);
        set(null);
        reveal("");
      }
    }).data.subscription;
    api("home")
      .then((value) => {
        if (active) set(value);
      })
      .catch((e) => {
        if (active) warn(e.message);
      });
    return () => {
      active = false;
      subscription?.unsubscribe();
    };
  }, []);
  const [recover, resetMode] = useState(false);
  const [active, change] = useState(0),
    [version, choose] = useState(""),
    [compact, fold] = useState(false);
  function navigate(next: number) {
    change(next);
    reveal("");
    window.scrollTo({ top: 0 });
  }
  const id = selected || home?.projects[0]?.id;
  const versions = home?.files.filter((f) => f.project === id) ?? [];
  const current = versions.find((f) => f.id === version) ?? versions[0];
  const files =
    home?.files.filter(
      (f) =>
        f.project === id && f.name.toLowerCase().includes(query.toLowerCase()),
    ) || [];
  function upload(file?: File) {
    if (!file || busy) return;
    void run(async () => {
      const form = new FormData();
      form.append("file", file);
      await api("projects/" + id + "/files", form);
      search("");
      await refresh();
    });
  }
  return (
    <main className={light ? "light" : ""}>
      <header>
        <svg viewBox="0 0 40 40" width="36" aria-hidden>
          {[16, 9, 2].map((y, i) => (
            <path
              key={y}
              transform={"translate(0 " + y + ")"}
              d="M2 10 20 1 38 10 20 19Z"
              fill={["#5260e3", "#8193ff", "#c0ceff"][i]}
              stroke="var(--bg)"
              strokeWidth="2"
            />
          ))}
          <path
            d="m11 13 9-5 8 4"
            stroke="#344bc7"
            strokeWidth="2"
            fill="none"
          />
        </svg>
        ModelForge AI
        <span className="grow" />
        <button aria-label="Change theme" onClick={() => theme(!light)}>
          <SunMoon />
        </button>
        {home && !changingPassword && (
          <button
            onClick={() =>
              run(async () => {
                reveal("");
                if (cloud) await cloud.auth.signOut();
                else await api("logout", {});
                pick("");
                navigate(0);
                choose("");
                search("");
                set(null);
              })
            }
          >
            <LogOut /> Sign out
          </button>
        )}
      </header>
      {error && <p role="alert">{error}</p>}
      {busy && <progress aria-label="Working" />}
      {changingPassword && cloud ? (
        <section>
          <form
            className="panel grid gap-5"
            onSubmit={(e) => {
              e.preventDefault();
              const form = e.currentTarget;
              const password = String(new FormData(form).get("password"));
              void run(async () => {
                const result = await cloud.auth.updateUser({ password });
                if (result.error) throw result.error;
                form.reset();
                const logout = await cloud.auth.signOut();
                if (logout.error) throw logout.error;
                setChangingPassword(false);
                set(null);
                toggle(false);
                warn("Password updated. Sign in with your new password.");
              });
            }}
          >
            <h2>Choose a new password</h2>
            <label>
              New password
              <input
                name="password"
                type="password"
                autoComplete="new-password"
                minLength={10}
                maxLength={128}
                required
              />
            </label>
            <button className="primary" disabled={busy}>
              Update password
            </button>
          </form>
        </section>
      ) : home === undefined ? (
        <section>
          Opening workspace… <button onClick={() => run(refresh)}>Retry</button>
        </section>
      ) : !home ? (
        <section className="welcome grid md:grid-cols-2 items-center gap-12 py-24">
          <div>
            <small>NO-CODE MACHINE LEARNING</small>
            <h1>
              From raw data
              <br />
              to deployed
              <br />
              <em>intelligence.</em>
            </h1>
            <p>
              Explore a dataset, compare models and serve predictions from a
              private workspace.
            </p>
            <svg
              viewBox="0 0 440 140"
              className="w-full max-w-md mt-8"
              aria-hidden
            >
              {Array.from({ length: 33 }, (_, i) => (
                <path
                  key={i}
                  d={
                    "M0 " +
                    (50 + i * 1.8) +
                    " C140 " +
                    (200 - i * 5) +
                    " 160 " +
                    (-80 + i * 7) +
                    " 265 68 S370 " +
                    (130 - i * 5) +
                    " 436 " +
                    (92 - i * 1.9)
                  }
                  stroke={i % 3 ? "#8074ff" : "#4aa4ff"}
                  strokeOpacity=".62"
                  strokeWidth=".9"
                  fill="none"
                />
              ))}
            </svg>
          </div>
          <form
            className="panel grid gap-5"
            onSubmit={(e) => {
              e.preventDefault();
              const f = new FormData(e.currentTarget);
              const data = {
                email: String(f.get("email")),
                password: String(f.get("password")),
              };
              run(async () => {
                if (requestLink && cloud) {
                  const result = await cloud.auth.resetPasswordForEmail(
                    data.email,
                    { redirectTo: window.location.origin + "/" },
                  );
                  if (result.error) throw result.error;
                  setRequestLink(false);
                  warn(
                    "If the email is registered, check your inbox for a password reset link.",
                  );
                  return;
                }
                if (recover) {
                  await api("auth-local/reset", {
                    ...data,
                    code: f.get("code"),
                  });
                  resetMode(false);
                  toggle(false);
                  warn("Password changed. Sign in again.");
                  return;
                }
                if (cloud) {
                  const r = register
                    ? await cloud.auth.signUp(data)
                    : await cloud.auth.signInWithPassword(data);
                  if (r.error) throw r.error;
                  if (!r.data.session) {
                    warn("Check your email to confirm your account.");
                    return;
                  }
                } else
                  await api("auth/" + (register ? "register" : "login"), data);
                await refresh();
              });
            }}
          >
            <h2>
              {requestLink
                ? "Recover account"
                : recover
                  ? "Reset password"
                  : register
                    ? "Create your account"
                    : "Welcome back"}
            </h2>
            {recover && (
              <label>
                Saved recovery code
                <input name="code" required type="password" />
              </label>
            )}
            <label>
              Email
              <input
                type="email"
                name="email"
                required
                placeholder="you@company.com"
              />
            </label>
            {!requestLink && (
              <label>
                {recover ? "New password" : "Password"}
                <input
                  type="password"
                  name="password"
                  required
                  minLength={10}
                  maxLength={128}
                  placeholder="At least 10 characters"
                />
              </label>
            )}
            <button className="primary" disabled={busy}>
              {requestLink
                ? "Send reset link"
                : recover
                  ? "Reset and revoke sessions and keys"
                  : register
                    ? "Create account"
                    : "Sign in"}
              <ArrowRight />
            </button>
            <button
              type="button"
              onClick={() => {
                resetMode(false);
                setRequestLink(false);
                toggle(!register);
                warn("");
              }}
            >
              {register ? "Already registered? Sign in" : "Create an account"}
            </button>
            {cloud && !register && (
              <button
                type="button"
                onClick={() => setRequestLink(!requestLink)}
              >
                {requestLink ? "Back to sign in" : "Forgot password?"}
              </button>
            )}
            {!cloud && !register && (
              <button type="button" onClick={() => resetMode(!recover)}>
                {recover ? "Back to sign in" : "Use a recovery code"}
              </button>
            )}
            {cloud && (
              <button
                type="button"
                onClick={() =>
                  run(async () => {
                    const { error } = await cloud.auth.signInWithOAuth({
                      provider: "google",
                    });
                    if (error) throw error;
                  })
                }
              >
                Continue with Google
              </button>
            )}
          </form>
        </section>
      ) : (
        <div className={compact ? "shell compact" : "shell"}>
          <nav aria-label="Workspace">
            <button
              aria-label="Toggle navigation"
              onClick={() => fold(!compact)}
            >
              <PanelLeft size={17} />
              <span>Workspace</span>
            </button>
            {tabs.map(([title, Icon], i) => (
              <button
                key={title}
                title={title}
                aria-label={title}
                aria-current={active === i ? "page" : undefined}
                onClick={() => navigate(i)}
              >
                <Icon size={18} />
                <span>{title}</span>
              </button>
            ))}
          </nav>
          <section className="dashboard">
            <small>PERSONAL WORKSPACE &nbsp; / &nbsp; {tabs[active][0]}</small>
            <h2 className="my-4">
              {active === 0 && home.profile ? home.profile + " · " : ""}
              {tabs[active][0]}
            </h2>
            {active === 0 ? (
              <>
                <details
                  className="panel mb-5"
                  onToggle={(e) => {
                    if (!e.currentTarget.open) reveal("");
                  }}
                >
                  <summary>Account &amp; activity</summary>
                  {!cloud && (
                    <form
                      className="grid gap-3 my-4"
                      onSubmit={(e) => {
                        e.preventDefault();
                        const form = e.currentTarget;
                        const remove =
                          (e.nativeEvent as SubmitEvent).submitter?.id ===
                          "delete-account";
                        if (
                          remove &&
                          !confirm(
                            "Permanently delete your account, all projects and all uploaded files?",
                          )
                        )
                          return;
                        run(async () => {
                          const result = await api(
                            remove ? "account/delete" : "account/recovery",
                            { password: new FormData(form).get("password") },
                          );
                          form.reset();
                          if (remove) {
                            navigate(0);
                            choose("");
                            set(null);
                            pick("");
                            search("");
                            reveal("");
                            return;
                          }
                          reveal(result.token);
                        });
                      }}
                    >
                      <p>
                        A new single-use recovery code replaces your previous
                        code. Save it securely before signing out.
                      </p>
                      <input
                        type="password"
                        name="password"
                        aria-label="Current password"
                        placeholder="Current password"
                        required
                      />
                      <button disabled={busy}>Generate recovery code</button>
                      <button id="delete-account" disabled={busy}>
                        Delete account
                      </button>
                    </form>
                  )}
                  {["profile", "keys"].map((action) => (
                    <form
                      key={action}
                      className="flex flex-wrap gap-3 my-4"
                      onSubmit={(e) => {
                        e.preventDefault();
                        const form = e.currentTarget;
                        run(async () => {
                          const result = await api(action, {
                            name: new FormData(form).get("name"),
                          });
                          if (action === "keys") {
                            reveal(result.token);
                            form.reset();
                          }
                          await refresh();
                        });
                      }}
                    >
                      <input
                        className="flex-1"
                        aria-label={
                          action === "profile" ? "Display name" : "Key label"
                        }
                        name="name"
                        placeholder={
                          action === "profile" ? "Display name" : "Key label"
                        }
                        defaultValue={action === "profile" ? home.profile : ""}
                        required
                        maxLength={100}
                      />
                      <button disabled={busy}>
                        {action === "profile"
                          ? "Save profile"
                          : "Issue read key"}
                      </button>
                    </form>
                  ))}
                  <p>
                    Read keys can only list projects via GET /api/v1/projects
                    with the X-API-Key header.
                  </p>
                  {secret && (
                    <div role="status">
                      Copy this key now. It cannot be retrieved later.
                      <code className="block break-all select-all">
                        {secret}
                      </code>
                      <button onClick={() => reveal("")}>Dismiss</button>
                    </div>
                  )}
                  {home.keys.map((k) => (
                    <div
                      key={k.id}
                      className="flex justify-between items-center my-2"
                    >
                      {k.name}
                      <button
                        disabled={busy}
                        onClick={() =>
                          run(async () => {
                            await api("keys/" + k.id + "/revoke", {});
                            reveal("");
                            await refresh();
                          })
                        }
                      >
                        Revoke
                      </button>
                    </div>
                  ))}
                  <h3 className="mt-6">Recent activity</h3>
                  {home.activity.length === 0 && <p>No activity yet.</p>}
                  {home.activity.map((a, i) => (
                    <p key={i}>
                      {new Date(a.created + "Z").toLocaleString()} · {a.action}
                    </p>
                  ))}
                </details>
                <div className="grid sm:grid-cols-3 gap-4">
                  {(
                    [
                      [Folder, "Projects", home.projects.length],
                      [Database, "Dataset versions", home.files.length],
                      [
                        HardDrive,
                        "Storage (KiB)",
                        (
                          home.files.reduce((a, f) => a + f.size, 0) / 1024
                        ).toFixed(2),
                      ],
                    ] as const
                  ).map(([Icon, label, value]) => (
                    <article className="panel" key={label}>
                      <Icon color="#8985ff" />
                      <p>{label}</p>
                      <h2>{value}</h2>
                    </article>
                  ))}
                </div>
                <OverviewMetrics api={api} />
                <Team key={id} api={api} id={id} />
                <form
                  className="flex flex-wrap gap-3 my-6"
                  onSubmit={(e) => {
                    e.preventDefault();
                    const form = e.currentTarget;
                    run(async () => {
                      pick(
                        await api("projects", {
                          name: new FormData(form).get("name"),
                        }),
                      );
                      form.reset();
                      search("");
                      await refresh();
                    });
                  }}
                >
                  <input
                    className="flex-1"
                    name="name"
                    required
                    pattern=".*\S.*"
                    maxLength={100}
                    placeholder="Project name"
                    aria-label="Project name"
                  />
                  <button className="primary" disabled={busy}>
                    <Plus />
                    Create new project
                  </button>
                </form>
                {!id ? (
                  <p>Create a project to upload your first dataset.</p>
                ) : (
                  <div className="panel grid gap-5">
                    <h3>Project datasets</h3>
                    <select
                      aria-label="Current project"
                      value={id}
                      onChange={(e) => {
                        pick(e.target.value);
                        search("");
                      }}
                    >
                      {home.projects.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                    <label
                      className="drop"
                      onDragOver={(e) => e.preventDefault()}
                      onDrop={(e) => {
                        e.preventDefault();
                        upload(e.dataTransfer.files[0]);
                      }}
                    >
                      <UploadCloud />
                      Drop a dataset or browse
                      <input
                        className="sr-only"
                        disabled={busy}
                        type="file"
                        accept=".csv,.xlsx,.json,.parquet"
                        onChange={(e) => {
                          upload(e.target.files?.[0]);
                          e.target.value = "";
                        }}
                      />
                      <p>CSV · XLSX · JSON · Parquet / 10 MiB max</p>
                    </label>
                    <Samples key={id} id={id} api={api} refresh={refresh} />
                    <input
                      aria-label="Search versions"
                      placeholder="Search versions…"
                      value={query}
                      onChange={(e) => search(e.target.value)}
                    />
                    {files.length === 0 && (
                      <p>
                        {query
                          ? "No matching versions"
                          : "Uploaded versions will appear here."}
                      </p>
                    )}
                    {files.map((f) => (
                      <details key={f.id}>
                        <summary>
                          {f.name} · {f.rows} rows × {f.columns.length} columns
                          · {new Date(f.created + "Z").toLocaleString()}
                        </summary>
                        <p>{f.columns.join(", ")}</p>
                        <div className="flex gap-2 flex-wrap">
                          <button
                            onClick={() => {
                              choose(f.id);
                              navigate(1);
                            }}
                          >
                            <ScanSearch />
                            Explore data
                          </button>
                          <button
                            className="primary"
                            onClick={() => {
                              choose(f.id);
                              navigate(2);
                            }}
                          >
                            <SlidersHorizontal />
                            Train model
                          </button>
                          <button
                            onClick={() =>
                              run(async () => {
                                const a = document.createElement("a");
                                a.href = URL.createObjectURL(
                                  await api("files/" + f.id, undefined, true),
                                );
                                a.download = f.name;
                                a.click();
                                setTimeout(
                                  () => URL.revokeObjectURL(a.href),
                                  10000,
                                );
                              })
                            }
                          >
                            <Download />
                            Download original
                          </button>
                        </div>
                      </details>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <>
                <div className="grid sm:grid-cols-2 gap-4 mb-6">
                  {id && (
                    <label>
                      Project
                      <select
                        value={id}
                        onChange={(e) => {
                          pick(e.target.value);
                          choose("");
                          search("");
                        }}
                      >
                        {home.projects.map((p) => (
                          <option value={p.id} key={p.id}>
                            {p.name}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                  {current && (
                    <label>
                      Dataset version
                      <select
                        value={current.id}
                        onChange={(e) => choose(e.target.value)}
                      >
                        {versions.map((v) => (
                          <option value={v.id} key={v.id}>
                            {v.name} · {v.id.slice(0, 8)}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                </div>
                {!current ? (
                  <div className="panel">
                    <h3>Start with a dataset</h3>
                    <p>
                      {id
                        ? "Upload your file or choose a sample dataset."
                        : "Create a project before adding data."}
                    </p>
                    <button onClick={() => navigate(0)}>
                      Open overview
                      <ArrowRight />
                    </button>
                  </div>
                ) : active === 1 ? (
                  <>
                    <Studio
                      key={current.id}
                      id={current.id}
                      api={api}
                      refresh={refresh}
                    />
                    <button
                      className="primary mt-5"
                      onClick={() => navigate(2)}
                    >
                      Train on selected version <ArrowRight />
                    </button>
                  </>
                ) : (
                  <Lab
                    key={current.id}
                    file={current}
                    api={api}
                    active={active}
                    navigate={navigate}
                  />
                )}
              </>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
