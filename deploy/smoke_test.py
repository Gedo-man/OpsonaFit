"""End-to-end check against a running deployment.

    python deploy/smoke_test.py http://127.0.0.1:8080

Fails (exit 1) unless the service is healthy, answers an in-scope question
from the bundled model with sources, and refuses an out-of-scope one.
"""

import json
import sys
import time
import urllib.request


def call(base: str, path: str, body: dict | None = None, timeout: float = 300) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main(base: str) -> int:
    health = call(base, "/health")
    print("health:", health)
    assert health["status"] == "ok" and health["chunks"] > 0 and health["models"] >= 1

    # The model can need a few seconds after the API is up.
    for _attempt in range(12):
        t = time.time()
        r = call(
            base, "/api/ask", {"question": "How much protein do endurance athletes need per day?"}
        )
        if not r.get("error"):
            break
        print("model not ready:", r["error"])
        time.sleep(10)
    print(f"answer in {time.time() - t:.1f}s from {r['model']}: {r['answer'][:200]!r}")
    assert r["answer"] and not r["abstained"] and len(r["sources"]) > 0, r

    r = call(base, "/api/ask", {"question": "Who won the 1998 football world cup?"})
    print("off-topic:", r["abstained"], repr(r["answer"][:120]))
    assert r["abstained"], r
    print("smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1].rstrip("/")))
