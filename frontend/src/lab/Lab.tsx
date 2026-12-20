import { Workspace } from "./Workspace";
import { Mode } from "./model";
import { useEffect, useState } from "react";
import { DocumentRecord, request } from "../api";
import { Config, defaults, download, Study, Summary } from "./model";
import { Setup } from "./Setup";
import { Results } from "./Results";
import "./lab.css";

export default function Lab({
  docs,
  mode,
  go,
  refresh,
}: {
  docs: DocumentRecord[];
  mode: Mode;
  go: (m: Mode) => void;
  refresh: () => Promise<void>;
}) {
  const [live, setLive] = useState<Config>({
    ...defaults,
    arms: [defaults.arms[0]],
  });
  const [liveVersion, bump] = useState(0);
  function send(c: Config) {
    setLive(c);
    bump((x) => x + 1);
    go("Chat");
  }
  const [history, setHistory] = useState<Summary[]>([]);
  const [id, select] = useState("");
  const [study, show] = useState<Study>();
  const [draft, setDraft] = useState(defaults);
  const [version, reset] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, warn] = useState("");
  const path = "/api/studies";
  const running = history.some((h) => h.status === "running");

  useEffect(() => {
    let stopped = false;
    let timer: number;
    async function load() {
      try {
        const list = await request<Summary[]>(path);
        if (stopped) return;
        setHistory(list);
        if (id) {
          const current = await request<Study>(path + "/" + id);
          if (stopped) return;
          show(current);
        }
        if (list.some((h) => h.status === "running"))
          timer = window.setTimeout(load, 850);
      } catch (e) {
        if (!stopped) warn(String(e));
      }
    }
    load();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [id, version]);
  function choose(key: string) {
    warn("");
    show(undefined);
    select(key);
    reset((v) => v + 1);
  }
  function setup(c: Config = defaults) {
    setDraft(c);
    choose("");
  }
  async function run(c: Config) {
    setBusy(true);
    try {
      const res = await request<{ id: string }>(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(c),
      });
      choose(res.id);
    } catch (e) {
      warn(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function remove() {
    if (
      !window.confirm(
        "Delete this experiment, its saved text and reviews permanently?",
      )
    )
      return;
    try {
      await request(path + "/" + id, { method: "DELETE" });
      setup();
    } catch (e) {
      warn(String(e));
    }
  }
  return (
    <>
      <div hidden={mode !== "Experiments"}>
        <div className="lab">
          <aside className="history">
            <button className="lab-secondary" onClick={() => setup()}>
              ＋ New experiment
            </button>
            <div className="line spread">
              <small>HISTORY</small>
              <small>{history.length}</small>
            </div>
            {!history.length && (
              <p>Completed and ongoing experiments appear here.</p>
            )}
            {history.map((h) => (
              <button
                key={h.id}
                className="saved"
                aria-pressed={h.id === id}
                onClick={() => choose(h.id)}
              >
                <b>{h.name}</b>
                <p>
                  {h.status} ·{" "}
                  {new Date(h.created).toLocaleString(undefined, {
                    day: "numeric",
                    month: "short",
                    hour: "2-digit",
                    minute: "2-digit",
                  })}
                </p>
              </button>
            ))}
          </aside>
          <div className="content stack">
            {error && (
              <div role="alert">
                {error}{" "}
                <button className="link" onClick={() => choose(id)}>
                  Retry
                </button>
              </div>
            )}
            {!id ? (
              <Setup
                key={version}
                initial={draft}
                docs={docs}
                openDocs={() => go("Documents")}
                send={send}
                start={run}
                disabled={busy || running}
              />
            ) : !study ? (
              <p>Opening experiment…</p>
            ) : (
              <>
                <div className="line spread">
                  <div>
                    <small>EXPERIMENT · {study.status.toUpperCase()}</small>
                    <h1>{study.name}</h1>
                  </div>
                  {study.status !== "running" && (
                    <div className="line">
                      <button
                        className="lab-secondary"
                        onClick={() =>
                          setup({
                            ...study.config,
                            name: (study.name + " copy").slice(0, 80),
                          })
                        }
                      >
                        Duplicate
                      </button>
                      {study.snapshot && (
                        <>
                          <button
                            className="lab-secondary"
                            onClick={() => download(study, true)}
                          >
                            CSV ↓
                          </button>
                          <button
                            className="lab-secondary"
                            title="Contains extracted document text"
                            onClick={() => {
                              if (
                                window.confirm(
                                  "Include the full extracted text, prompts and review notes in this download?",
                                )
                              )
                                download(study);
                            }}
                          >
                            Full JSON ↓
                          </button>
                        </>
                      )}
                      <button className="link danger" onClick={remove}>
                        Delete
                      </button>
                    </div>
                  )}
                </div>
                {study.status === "running" ? (
                  <section className="paper stack" role="status">
                    <h3>{study.stage}</h3>
                    <progress className="w-full" />
                    <p>Cancellation takes effect between steps.</p>
                    <button
                      className="lab-secondary"
                      onClick={() =>
                        request(path + "/" + id + "/cancel", {
                          method: "POST",
                        }).catch((e) => warn(String(e)))
                      }
                    >
                      Cancel experiment
                    </button>
                  </section>
                ) : study.status === "complete" && study.snapshot ? (
                  <Results
                    send={send}
                    key={study.id}
                    study={study}
                    snap={study.snapshot}
                    refresh={(reviews) =>
                      show((prev) =>
                        prev?.id === id ? { ...prev, reviews } : prev,
                      )
                    }
                  />
                ) : (
                  <section className="paper stack">
                    <h3>{study.status}</h3>
                    <p>{study.stage}</p>
                    <p>
                      Duplicate this setup to retry. Partial data, when
                      available, is included in the export.
                    </p>
                  </section>
                )}
              </>
            )}
          </div>
        </div>
      </div>
      <div hidden={mode !== "Documents" && mode !== "Chat"}>
        <Workspace
          key={liveVersion}
          mode={mode}
          go={go}
          refresh={refresh}
          docs={docs}
          initial={live}
          compare={(c) => {
            setup(c);
            go("Experiments");
          }}
        />
      </div>
    </>
  );
}
