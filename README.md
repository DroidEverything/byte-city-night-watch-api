# Night Watch — Byte City AI Hackathon (Mission 01)

Real-time fraud rule engine API for Byte City Bank.

## Tech Stack

- **Language / Runtime**: Python 3
- **Framework**: FastAPI + Uvicorn (async single-process event loop)
- **Hosting Platform**: Render Free Web Service

## Setup Instructions

1. Clone the repository:
   ```bash
   git clone <REPO_URL>
   cd <REPO_DIR>
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run Instructions

Start the server locally:

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

Verify the health endpoint:

```bash
curl -i http://localhost:8000/health
```

Expected response: HTTP `200` with `{"status":"ok"}`.

Run the test suite:

```bash
pytest -v
```

## API Endpoints

- `GET /health` — Returns HTTP `200` with `{"status":"ok"}`.
- `POST /decide` — Accepts one bank event JSON object and returns the synchronous fraud decision JSON.

## AI Coding Assistants Used

- Antigravity / Gemini — Used for specification analysis, system design, implementation, testing, and documentation.

## Credits and Third-Party Resources

- FastAPI (`MIT License`)
- Uvicorn (`BSD-3-Clause License`)
- Pydantic (`MIT License`)
- tzdata (`Apache-2.0 License`)
- HTTPX (`BSD-3-Clause License`)
- Pytest (`MIT License`)
