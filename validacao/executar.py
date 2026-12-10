"""Reavalia os pesos distribuídos no split oficial de teste do BANKING77."""

import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from supportops.classifier import predict

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
with urlopen(URL, timeout=60) as response:
    raw = response.read()
digest = hashlib.sha256(raw).hexdigest()
assert digest == "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"
linhas = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
aceitos = acertos = primeiro = 0
for row in linhas:
    result = predict(row["text"])
    aceitos += int(result["accepted"])
    acertos += result["intent"] == row["category"]
    primeiro += bool(result["top"]) and result["top"][0]["intent"] == row["category"]
assert len(linhas) == 3080 and len({r["category"] for r in linhas}) == 77
print(
    json.dumps(
        dict(
            fonte=URL,
            sha256=digest,
            exemplos=len(linhas),
            classes=77,
            aceitos=aceitos,
            encaminhados_para_revisao=len(linhas) - aceitos,
            acertos_entre_aceitos=acertos,
            acertos_primeira_opcao=primeiro,
            precisao_entre_aceitos=round(acertos / aceitos, 6),
        ),
        indent=2,
    )
)
