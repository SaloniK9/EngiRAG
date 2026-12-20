"""Small single-process job runner. SQLite keeps snapshots separate from live chunks."""

import json
import sqlite3
import zlib
from datetime import datetime, timezone
from threading import Event, Lock, Thread
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, Field

from app.study_engine import Study, Live, execute


class Claim(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    verdict: Literal["supported", "unsupported", "contradicted", "uncertain"]
    evidence: str = Field(default="", max_length=800)


class Review(BaseModel):
    abstained: bool = False
    claims: list[Claim] = Field(max_length=100)


class Cancelled(Exception):
    cancelled = True


def register_studies(app, repo, client, library):
    @app.post("/api/workspace")
    def workspace(config: Live):
        config.questions = " ".join(config.questions.splitlines()).strip()
        if not config.inspect_only and not config.questions.strip():
            raise HTTPException(422, "Enter a question.")
        try:
            data = execute(config, repo, client, lambda *args: None, library)
        except Exception as exc:
            raise HTTPException(422, str(exc)) from exc
        if data["arms"][0].get("error"):
            raise HTTPException(422, data["arms"][0]["error"])
        return data

    lock = Lock()
    active = {}

    def connect():
        db = sqlite3.connect(repo.database_path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS studies (
            id TEXT PRIMARY KEY, name TEXT, created TEXT, status TEXT, stage TEXT,
            config TEXT, snapshot BLOB, reviews TEXT DEFAULT '{}')""")
        db.execute("UPDATE studies SET status='interrupted' WHERE status='running'")

    def require(db, sid):
        row = db.execute("SELECT * FROM studies WHERE id=?", (sid,)).fetchone()
        if not row:
            raise HTTPException(404, "Unknown study.")
        return row

    def run(sid, config, stop):
        partial = None

        def checkpoint(stage, snapshot=None):
            nonlocal partial
            if snapshot:
                partial = snapshot
            if stop.is_set():
                raise Cancelled()
            with connect() as db:
                if snapshot and (
                    config.generate
                    or snapshot.get("generator")
                    or snapshot.get("embedder")
                ):
                    data = zlib.compress(json.dumps(snapshot).encode(), level=1)
                    db.execute(
                        "UPDATE studies SET stage=?, snapshot=? WHERE id=?",
                        (stage, data, sid),
                    )
                else:
                    db.execute("UPDATE studies SET stage=? WHERE id=?", (stage, sid))

        try:
            partial = execute(config, repo, client, checkpoint, library)
            status, stage = "complete", "Complete"
        except Cancelled:
            status, stage = "cancelled", "Cancelled between steps"
        except Exception as error:
            status, stage = "failed", str(error)[:450] or "Study failed"
        try:
            data = zlib.compress(json.dumps(partial).encode()) if partial else None
            with connect() as db:
                db.execute(
                    "UPDATE studies SET status=?,stage=?,snapshot=? WHERE id=?",
                    (status, stage, data, sid),
                )
        finally:
            with lock:
                active.pop(sid, None)

    @app.get("/api/studies")
    def history():
        with connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT id,name,created,status,stage FROM studies ORDER BY created DESC"
                )
            ]

    @app.post("/api/studies", status_code=202)
    def start_study(config: Study):
        with lock:
            if active:
                raise HTTPException(409, "A study is already running.")
            sid, stop = uuid4().hex, Event()
            with connect() as db:
                db.execute(
                    "INSERT INTO studies(id,name,created,status,stage,config) VALUES(?,?,?,?,?,?)",
                    (
                        sid,
                        config.name,
                        datetime.now(timezone.utc).isoformat(),
                        "running",
                        "Preparing",
                        config.model_dump_json(),
                    ),
                )
            active[sid] = stop
            Thread(target=run, args=(sid, config, stop), daemon=True).start()
            return {"id": sid}

    @app.get("/api/studies/{sid}")
    def study(sid: str):
        with connect() as db:
            row = dict(require(db, sid))
        row["config"] = json.loads(row["config"])
        row["reviews"] = json.loads(row["reviews"])
        if row["status"] == "running":
            row["snapshot"] = None
        if row["snapshot"]:
            row["snapshot"] = json.loads(zlib.decompress(row["snapshot"]))
        return row

    @app.post("/api/studies/{sid}/cancel")
    def cancel(sid: str):
        with lock:
            if sid in active:
                active[sid].set()
        return {"requested": True}

    @app.delete("/api/studies/{sid}")
    def delete(sid: str):
        with lock:
            if sid in active:
                raise HTTPException(409, "Stop this study before deleting it.")
            with connect() as db:
                db.execute("DELETE FROM studies WHERE id=?", (sid,))
        return {"deleted": True}

    @app.post("/api/studies/{sid}/review/{side}/{number}")
    def review(sid: str, side: int, number: int, body: Review):
        with connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = require(db, sid)
            if row["status"] != "complete" or side < 0 or number < 0:
                raise HTTPException(400, "Select a completed answer.")
            arms = json.loads(zlib.decompress(row["snapshot"]))["arms"]
            if side >= len(arms):
                raise HTTPException(404, "Pipeline not found.")
            responses = arms[side]["rows"]
            if (
                number >= len(responses)
                or not responses[number].get("answer", "").strip()
            ):
                raise HTTPException(400, "No answer to review.")
            if body.abstained == bool(body.claims) or any(
                not c.text.strip() for c in body.claims
            ):
                raise HTTPException(
                    400, "Choose abstention or enter a claim for each statement."
                )
            reviews = json.loads(row["reviews"])
            reviews[f"{side}-{number}"] = {
                **body.model_dump(),
                "updated": datetime.now(timezone.utc).isoformat(),
            }
            db.execute(
                "UPDATE studies SET reviews=? WHERE id=?", (json.dumps(reviews), sid)
            )
        return reviews
