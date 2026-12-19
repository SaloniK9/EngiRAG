"""Rebuild the bundled text cache from the three original PDF files."""

import json
import hashlib
from dataclasses import asdict
from app.config import PROJECT_ROOT
from app.ingestion.parser import parse_document

dataset = PROJECT_ROOT / "evaluation_dataset"
sources = json.loads((dataset / "questions_v0.1.json").read_text())["source_documents"]
for path in (PROJECT_ROOT / ".app-data/uploads").glob("*.pdf"):
    pdf = path.read_bytes()
    digest = hashlib.sha256(pdf).hexdigest()
    name = next(s["name"] for s in sources if s["sha256"] == digest)
    segments, meta = parse_document(digest, name, pdf)
    print(name, len(segments), flush=True)
    (dataset / (digest + ".json")).write_text(
        json.dumps([asdict(s) for s in segments]), encoding="utf8"
    )
