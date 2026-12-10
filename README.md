# Night Watch — Byte City AI Hackathon (Mission 01)

Real-time fraud rule engine API for **Byte City Bank**, built for Mission 01 (Online Preliminary Round) of the Byte City AI Hackathon (RUET CSE Fest 2K27).

The service ingests streaming banking and security events over HTTP, restores per-session sequence order across out-of-order deliveries and retries, compiles natural-English fraud rules deterministically, evaluates rolling Dhaka-time behavioral features, and applies balances, holds, freezes, and analyst verdicts cleanly within strict latency bounds.

---

## Live Deployment

- **Hosted HTTPS Base URL**: https://byte-city-night-watch-api.onrender.com
- **Health Endpoint**: https://byte-city-night-watch-api.onrender.com/health (`HTTP 200`, `{"status":"ok"}`)
- **Decision Endpoint**: `POST /decide`

---

## Tech Stack

- **Language / Runtime**: Python 3
- **Web Framework**: FastAPI
- **ASGI Server**: Uvicorn (single async worker process keeping per-session coordination in one `asyncio` event loop)
- **HTTP Client / Test Harness**: HTTPX (`ASGITransport` + live verification), Pytest + AnyIO
- **Timezone Support**: Standard-library `zoneinfo` + `tzdata` (`Asia/Dhaka`, UTC+06:00)
- **Hosting Platform**: Render Web Service (Free tier, configured via `render.yaml`)

---

## Repository Structure

| Path | Purpose |
|---|---|
| `src/__init__.py` | Package marker |
| `src/main.py` | FastAPI app (`GET /health`, `POST /decide`), raw JSON body parsing (`NaN`/`Infinity` rejection) |
| `src/validation.py` | Schema, strict type (`int` vs `bool`), enum, `Asia/Dhaka` timestamp (`received_at >= ts`), and date validation |
| `src/session.py` | Per-session `asyncio.Condition` OOO waiter (`gap_timeout_ms`), idempotency cache, 7-step money pipeline, `ANALYST_VERDICT`, and session pruning |
| `src/compiler.py` | Deterministic natural-English to AST rule compiler (`all`, `any`, `not`, comparison/list/missing ops) |
| `src/features.py` | Fact & history engine implementing 8 built-in facts, 44 time-windowed `f.*` features, and 36 `event.*` fields |
| `src/engine.py` | AST condition evaluator, NFC Unicode + case-insensitive Bangla `contains_any`, priority `(priority, id)` rule resolution, `facts` filter, and explanations |
| `tests/test_night_watch.py` | End-to-end API suite, `Night_Watch_Night_0.json` out-of-order replay, timeouts, 30-request concurrency bursts, ledger & verdict flows |
| `tests/test_exhaustive_coverage.py` | Exhaustive coverage across all 8 built-ins, 44 history features, `422` semantics, NFC Bangla matching, and multi-session isolation |
| `tests/test_adversarial_audit.py` | Regression tests for nested grammar precedence, multi-word list headers, type mismatches, and concurrent gap races |
| `tests/verify_live.py` | Standalone live HTTP verifier against any local or deployed base URL |
| `Night_Watch_Night_0.json` | Official Night 0 reference delivery trace used by automated verification |
| `requirements.txt` | Python dependency manifest |
| `render.yaml` | Render Blueprint service specification |

---

## Architecture and Core Design

1. **Pre-Turn Validation (`400`)**:
   - Raw JSON bodies are decoded with `NaN` / `Infinity` rejected (`400 MALFORMED_JSON`).
   - Required keys, strict integer/boolean types, enums, `+06:00` timestamps (`received_at >= ts`), and session/account existence are validated **before** taking a `seq` turn so `400` errors never consume a turn or block later events.
2. **Per-Session Ordering & Concurrency (`src/session.py`)**:
   - Every `session_id` is isolated and serialized using `asyncio.Condition`.
   - Out-of-order events (`seq > next_seq`) wait up to `config.gap_timeout_ms` for the missing `seq`; expired slots are marked stale (`409 STALE_SEQ`), while exact duplicates return the cached original response (`409 PAYLOAD_MISMATCH` if the payload differs).
3. **Deterministic Sub-Millisecond Rule Compilation (`src/compiler.py`)**:
   - Compiles English rules from `SESSION_START` and `RULES_UPDATE` purely deterministically (`< 1 ms`, zero external network or LLM latency during `/decide`), eliminating any risk of exceeding the 8-second SLA.
   - Failed compilations return `422 COMPILATION_FAILED`, consume the `seq` turn, and fall back safely (`default` empty rules on `SESSION_START`, previous ruleset on `RULES_UPDATE`).
4. **7-Step Money Pipeline & Rolling History (`src/features.py`, `src/engine.py`)**:
   - Enforces `SALARY_CREDIT` / `REMITTANCE_IN` credits (even on frozen accounts), permanent `FREEZE` checks, balance checks, rule evaluation in ascending `(priority, id)` order, per-Dhaka-hour `hold_capacity_per_hour` conversion to `APPROVE` + `HOLD_CAPACITY_EXCEEDED`, `INTERNAL` transfer receiver crediting, and `ANALYST_VERDICT` (`FRAUD` / `LEGIT`) settlement.

---

## Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone https://github.com/DroidEverything/byte-city-night-watch-api.git
   cd byte-city-night-watch-api
   ```

2. **Create a virtual environment (recommended)**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Run Instructions

1. **Start the API locally**:
   ```bash
   uvicorn src.main:app --host 0.0.0.0 --port 8000
   ```

2. **Check health endpoint**:
   ```bash
   curl -i http://localhost:8000/health
   ```
   Expected output: `HTTP 200` with `{"status":"ok"}`.

3. **Run the full automated test suite**:
   ```bash
   python -m pytest -v
   ```
   Expected result: `27 passed`.

4. **Verify a local or live deployed server against Night 0**:
   ```bash
   python tests/verify_live.py http://localhost:8000
   # or against the deployed Render service:
   python tests/verify_live.py https://byte-city-night-watch-api.onrender.com
   ```

---

## API Contract Summary

- `GET /health` -> HTTP `200`, `{"status": "ok"}`
- `POST /decide` -> Synchronous JSON decision:
  - `200`: Non-money `ACK` (`decision`, `reason_codes`, `matched_rules`, `actions`) or money decision (`APPROVE` | `HOLD` | `DECLINE`, `reason_codes`, `matched_rules`, `actions`, `balance_after`, `facts`, `explanation`).
  - `400`: `MALFORMED_JSON`, `MISSING_FIELD`, `INVALID_FIELD`, `UNKNOWN_TYPE`, `UNKNOWN_SESSION`, `UNKNOWN_ACCOUNT`
  - `409`: `PAYLOAD_MISMATCH`, `STALE_SEQ`
  - `422`: `COMPILATION_FAILED`

---

## Deployment (Render)

Deployment uses [render.yaml](render.yaml):
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `uvicorn src.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path**: `/health`

---

## AI Coding Assistants Used

- **Antigravity / Google Gemini** — Used for problem statement and rule-language analysis, system architecture design, implementation of the compiler/engine/session pipeline, and unit/adversarial test development.
- **Astra** — Used for blind black-box specification test generation to surface additional validation and grammar edge cases.

---

## Credits and Third-Party Resources

- [FastAPI](https://fastapi.tiangolo.com/) (`MIT License`)
- [Uvicorn](https://www.uvicorn.org/) (`BSD-3-Clause License`)
- [Pydantic](https://docs.pydantic.dev/) (`MIT License`)
- [tzdata](https://pypi.org/project/tzdata/) (`Apache-2.0 License`)
- [HTTPX](https://www.python-httpx.org/) (`BSD-3-Clause License`)
- [Pytest](https://docs.pytest.org/) (`MIT License`)
- [AnyIO](https://anyio.readthedocs.io/) (`MIT License`)
