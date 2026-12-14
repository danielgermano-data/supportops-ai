"""Exercise the public HTTP contract of a running local n8n instance."""
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def post(text):
    req = Request("http://127.0.0.1:5678/webhook/supportops-triagem",
                  data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=10) as res:
        return json.load(res)


for attempt in range(60):
    try:
        response = post("cobrança duplicada, duas entradas iguais")
        break
    except (URLError, ConnectionError):
        if attempt == 59:
            raise
        time.sleep(2)

assert response["documents"][0]["id"] == "RB-03", response
assert response["status"] == "needs_review"
unknown = post("zxqvzxqv")
assert unknown["documents"] == [] and unknown["reason"] == "no_matching_procedure"
try:
    post("x")
except HTTPError as exc:
    assert 400 <= exc.code < 600
else:
    raise AssertionError("Invalid ticket returned HTTP success")
print("Webhook validated: RB-03, empty list for unknown terms, error for invalid input.")
