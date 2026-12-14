"""Mede a rota local de busca com o gabarito reservado de sete perguntas."""
import json
import math
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from supportops.api import app

cases = json.loads((root / "validacao/consultas_variacao.json").read_text(encoding="utf-8"))
com_fonte = sum(esperada is not None for _, esperada in cases)
top1 = top3 = falsos = revisao = 0
tempos = []
with TestClient(app) as client:
    for pergunta, esperada in cases:
        inicio = time.perf_counter()
        resposta = client.post("/api/search", json={"text": pergunta})
        tempos.append((time.perf_counter() - inicio) * 1000)
        resposta.raise_for_status()
        payload = resposta.json()
        ids = [d["id"] for d in payload["documents"]]
        revisao += payload["status"] == "needs_review"
        if esperada:
            top1 += ids[:1] == [esperada]
            top3 += esperada in ids[:3]
        else:
            falsos += bool(ids)
tempos.sort()
def percentil(p):
    return round(tempos[math.ceil(p * len(tempos)) - 1], 2)

print(json.dumps({"perguntas": len(cases), "com_fonte": com_fonte, "acertos_top1": top1,
                  "acertos_top3": top3, "sem_fonte": len(cases)-com_fonte,
                  "sem_fonte_com_candidato_indevido": falsos, "em_revisao": revisao,
                  "latencia_ms_p50": percentil(0.50), "latencia_ms_p95": percentil(0.95),
                  "ambiente": "TestClient, busca lexical em processo, uma passagem, sem LLM"},
                 ensure_ascii=False, indent=2))
