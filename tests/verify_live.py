"""Live HTTP verification script for deployed Night Watch service.

Usage:
    python tests/verify_live.py https://your-service.onrender.com
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx


async def verify(base_url: str) -> None:
    base = base_url.rstrip("/")
    async with httpx.AsyncClient(base_url=base, timeout=90.0) as client:
        # 1. Health check (allows Render cold start up to 90s)
        h = await client.get("/health")
        assert h.status_code == 200 and h.json() == {"status": "ok"}, f"Health failed: {h.status_code} {h.text}"
        print("[OK] GET /health -> 200 {'status': 'ok'}")

        # 2. Replay Night_Watch_Night_0.json with unique session_id so re-runs never collide
        night0 = json.loads((Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json").read_text(encoding="utf-8"))
        deliveries = night0["deliveries"]
        live_sid = f"LIVE-N0-{uuid.uuid4().hex[:8]}"

        def clone_ev(idx: int) -> dict[str, Any]:
            ev = json.loads(json.dumps(deliveries[idx]["event"]))
            ev["session_id"] = live_sid
            return ev

        # seq 1 alone
        r1 = await client.post("/decide", json=clone_ev(0), timeout=8.0)
        assert r1.status_code == deliveries[0]["status"] and r1.json() == deliveries[0]["body"]

        # seq 2
        r2 = await client.post("/decide", json=clone_ev(1), timeout=8.0)
        assert r2.status_code == deliveries[1]["status"] and r2.json() == deliveries[1]["body"]

        # OOO wave [4, 3]
        async def send_delayed(idx: int, delay_s: float) -> tuple[int, dict[str, Any]]:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            resp = await client.post("/decide", json=clone_ev(idx), timeout=8.0)
            return resp.status_code, resp.json()

        res4, res3 = await asyncio.gather(send_delayed(3, 0.0), send_delayed(2, 0.04))
        assert res4 == (deliveries[3]["status"], deliveries[3]["body"])
        assert res3 == (deliveries[2]["status"], deliveries[2]["body"])

        # Remaining deliveries (5, 6, 7)
        for idx in range(4, len(deliveries)):
            resp = await client.post("/decide", json=clone_ev(idx), timeout=8.0)
            assert resp.status_code == deliveries[idx]["status"]
            got = resp.json()
            exp = deliveries[idx]["body"]
            for k in ("decision", "reason_codes", "matched_rules", "actions"):
                assert got[k] == exp[k], f"seq {idx+1} {k}: {got[k]} != {exp[k]}"
            if "balance_after" in exp:
                assert got["balance_after"] == exp["balance_after"]
            if "facts" in exp:
                assert got["facts"] == exp["facts"]

        print(f"[OK] Night_Watch_Night_0 replay (session={live_sid}) passed all 7 deliveries!")

        # 3. Duplicate idempotency + validation 400 check
        dup = await client.post("/decide", json=clone_ev(5), timeout=8.0)
        assert dup.status_code == 200 and dup.json()["decision"] == "HOLD"

        bad = await client.post("/decide", content=b"{bad-json", headers={"content-type": "application/json"}, timeout=8.0)
        assert bad.status_code == 400 and bad.json() == {"error": "MALFORMED_JSON"}
        print("[OK] Duplicate idempotency and 400 MALFORMED_JSON passed!")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tests/verify_live.py <BASE_URL>")
        sys.exit(2)
    asyncio.run(verify(sys.argv[1]))
