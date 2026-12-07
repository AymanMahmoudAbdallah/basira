# BASIRA - export from the Colab VM

This archive is the full working tree that was serving the app tonight:
- `basira/frontend/` the four-screen web UI (index.html, styles.css, app.js) that the API serves at `/`
- `basira/app/` the FastAPI backend, including `app/api/main.py` (routes, /health, chunked upload init/put/complete, jobs) and `app/services/chunk_uploads.py` (on-disk chunk store, 6h TTL, 8 concurrent sessions)
- `basira/run_app.py` the server entry point

## How it was started (this is the exact command that was running)
```
cd /content/basira
BASIRA_MAX_UPLOAD_MB=200 python3 run_app.py
```
It listens on 0.0.0.0:8000. The frontend directory is mounted as static at `/`.

## Public reachability
Two tunnels were pointed at port 8000:
- ngrok, bound explicitly to the account's dev domain: `ngrok http 8000 --url=octopus-unglazed-cane.ngrok-free.dev`
- a Cloudflare quick tunnel: `cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate`

`supervisor4.py` (also in this archive at `supervisor4.py`) checked `/health` every 45 s, preferred the ngrok hostname, fell back to the quick tunnel, and wrote the live one to `/content/live_url.txt`. It could not restart the API process because its process matcher looked for `uvicorn` while the server runs as `python3 run_app.py`.

## What is NOT in this archive
The Colab notebook's setup cells (cell 1 dependency installs and model warm-up, cell 2 starting the API and the tunnel) are not part of the repository, so their exact lines are not recoverable from the VM. They live in the notebook itself: Google Drive id 1oShbqire8fnlXoZP45T8pMoBQ8I2cQow. Re-running those cells on a fresh runtime is what installs the Python packages and loads the models (YOLO11 detector, BoTSORT tracker, Qwen2.5-VL-7B-Instruct) before `run_app.py` is started.

## State at export time
- served styles.css: the 8,118-byte version plus a narrow-screen guard; the v2 result-card guard was NOT live when this archive was made
- known open defect: `.result-inner` scrolls horizontally on narrow phones (389 px of content in a 331 px box at a 382 px viewport)
- the last 125 MB run completed end to end (208.68 s wall clock) with zero tracked objects for the target it was given
