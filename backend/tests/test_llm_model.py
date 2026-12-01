"""Smoke test of the real local LLM: loads offline from the image, grammar-constrained output parses."""

import pytest
from app.llm import classify as cl
from app.llm import runtime

pytestmark = pytest.mark.skipif(not runtime.ENABLED, reason="LLM_ENABLED=off")


def test_gguf_loads_offline_and_output_obeys_the_schema():
    rt = runtime.Runtime()
    schema = cl.schema(["RS-6", "RS-4"])
    msgs = [
        {"role": "system", "content": cl.SYSTEM},
        {
            "role": "user",
            "content": "INCIDENT:\nTLS certificate for api-edge expired; clients failed handshakes.\n\n"
            "CANDIDATE CLAUSES:\n[RS-6] Certificates: TLS certificates must be renewed more than 14 days before expiry.\n"
            "[RS-4] Backups: Backups must be enabled and encrypted.\n\nAnswer with JSON.",
        },
    ]
    out, prov = rt.generate_json(msgs, schema, max_tokens=200)
    assert "_invalid_json" not in out, out
    assert out["clause_id"] in ("RS-6", "RS-4", "none") and set(schema["required"]) <= set(out)
    assert prov["model"].startswith(runtime.REPO) and prov["seconds"] >= 0
    # the decision layer runs on real output
    assert out["clause_id"] == "RS-6"
