"""Replay a small, fixed challenge set against the actual HTTP search endpoint."""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from supportops.api import app

case_file = sys.argv[1] if len(sys.argv) > 1 else "consultas_triagem.json"
cases = json.loads(Path(__file__).with_name(case_file).read_text(encoding="utf-8"))
with TestClient(app) as client:
    for question, expected in cases:
        response = client.post("/api/search", json={"text": question})
        response.raise_for_status()
        result = response.json()
        candidates = [doc["id"] for doc in result["documents"]]
        assert result["status"] == "needs_review"
        print(json.dumps({"query": question, "expected": expected, "candidates": candidates,
                          "decision": result.get("status"), "top1_matches": next(iter(candidates), None) == expected},
                         ensure_ascii=False))
