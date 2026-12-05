# Basira deployment: GitHub Pages frontend + Kaggle AI backend

```
Browser -> GitHub Pages (static site, https://USER.github.io/REPO/)
        -> HTTPS API calls -> Cloudflare Quick Tunnel (https://random.trycloudflare.com)
        -> FastAPI on Kaggle (127.0.0.1:8000) -> single GPU worker -> YOLO11 + tracking + events
           -> clip selection -> Qwen2.5-VL -> JSON/Pydantic validation -> evidence reconciliation -> description
```

GitHub Pages only serves static files. It cannot proxy to Kaggle. The browser calls the tunnel URL directly.

## 1. Publish the frontend (already done)
The frontend is published at **https://aymanmahmoudabdallah.github.io/basira/** from https://github.com/AymanMahmoudAbdallah/basira, with Pages source set to **GitHub Actions**. Push changes under `frontend/` and the workflow redeploys automatically. The original one-time setup, for a fork or a new repository:
1. Make the contents of this folder the root of a GitHub repository (so `frontend/` and `.github/` sit at the root), for example `AymanMahmoudAbdallah/basira`.
2. Repo Settings -> Pages -> Build and deployment -> Source: **GitHub Actions**.
3. Push to `main`. The workflow `.github/workflows/pages.yml` validates `frontend/` (`scripts/validate_frontend.py`, `node --check`) and deploys it.
4. Site URL: `https://<github-user-lowercase>.github.io/<repo>/`.

The site is plain HTML/CSS/JS with relative paths, so it works under the `/<repo>/` sub-path.

## 2. Start the backend on Kaggle (every session)
1. Upload this repository as a Kaggle dataset (it must contain `app/api/main.py`). Attach it, the `best.pt` dataset, and optionally `sample2.mp4`.
2. Notebook settings: Accelerator **GPU T4 x2**, Internet **On**.
3. Optional Kaggle Secrets: `BASIRA_API_TOKEN` (fixed token, 16+ chars), `GITHUB_USER`, `GITHUB_REPO`.
4. Open `notebooks/Basira_Updated.ipynb` and run cells A1 to A15 in order. A15 prints which of these are proven: backend running, models initialized, tunnel connected, public health OK, frontend reachable, full video analysis verified.
5. Open the **connect link** printed by A13. It looks like `https://USER.github.io/REPO/#api=<tunnel>&token=<token>`. The part after `#` is never sent to any server; the page stores it in the browser's local storage and removes it from the address bar.
6. Keep A16 running while people use the site. Run A17 to shut down.

## 3. How the frontend finds the API
The tunnel hostname changes each run, so it is never in the source. Order of lookup in `frontend/app.js`:
1. `#api=...&token=...` in the connect link (fragment is removed after reading),
2. browser local storage (previous connection),
3. `frontend/config.json` `apiBaseUrl` (URL only; use this only with a stable named tunnel on your own domain),
4. the "Connect manually" form on the page.

Trade-offs considered:
- Stable named Cloudflare tunnel: needs a Cloudflare account and a domain you own. Best for permanent use; not assumed here.
- Pushing the new URL to GitHub from Kaggle: needs a write token inside Kaggle and a commit per session; rejected because it puts a long-lived credential in the notebook.
- Connect link (chosen): no credentials in Git, no extra service. Cost: the person starting Kaggle opens the link once per session.

## 4. API
All JSON. Except `/health`, send `Authorization: Bearer <token>`.

| Method and path | Purpose |
|---|---|
| `GET /health` | `backend`, `pipeline_ready`, `pipeline_state` (initializing/ready/failed), detector and VLM status, GPU count and names, queue state, limits. No auth. |
| `GET /api/classes` | Class list from `models/data.yaml` (20 classes). |
| `POST /api/analyze` | multipart: `video` (file), `target_class`, optional `language` (en/ar), `sampling_fps` (0.5-5), `max_vlm_frames` (4-24), `conf_threshold` (0.05-0.95). Returns `202 {job_id, status, queue_position}`. |
| `GET /api/jobs/{id}` | `status` (queued/running/completed/failed), per-stage state with timestamps, queue position, error. |
| `GET /api/jobs/{id}/result` | Final result: description, VLM fields with validation flags, temporal events, reconciliation, diagnostics. 409 if not finished, 422 if failed, 404 if unknown. |

Errors: 401 bad token, 404 unknown job (also after a backend restart), 413 too large, 415 unsupported format, 422 invalid input or invalid video, 429 queue full, 503 models not ready. Messages never contain file paths.

Stages are reported only when the pipeline signals them: `upload_validated`, `detection_tracking` (preprocessing, YOLO and BoT-SORT run inside one existing call), `temporal_events`, `clip_selection`, `vlm_analysis` (includes JSON parsing and Pydantic validation), `evidence_reconciliation`, `final_description`. No percentages are invented.

## 5. Security
- Bearer token (constant-time compare). The server refuses to start without a token of 16+ characters unless `BASIRA_ALLOW_NO_AUTH=true` (dev only). The notebook generates a fresh token per session or uses a Kaggle Secret.
- CORS allows only `BASIRA_ALLOWED_ORIGINS` (the github.io origin). A wildcard is rejected.
- Upload limit 95 MB (Cloudflare documents 100 MB for proxied requests), extension allow-list `.mp4 .avi .mov`, OpenCV decode check, sanitized filenames, UUID job ids, one job directory per job.
- Uploaded video is deleted when its job ends; job results and outputs expire after 6 hours; A17 deletes everything.
- Single worker thread, queue limit 5.
- The token is in the connect link only. Clear the A13 output before saving or sharing a notebook version.
- Anyone who has the tunnel URL can reach `/health`; everything else needs the token.

## 6. Known limits
- Quick Tunnels have no uptime guarantee, a new URL every run, max 200 in-flight requests, and no Server-Sent Events (the frontend polls). Source: https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/
- `cloudflared` needs outbound port 7844 (TCP or UDP). A11 checks this first.
- Jobs are held in memory. If Kaggle restarts, jobs are lost and the site says so.
- Kaggle sessions end (idle or time limit). The site then shows: "Basira AI backend is currently offline. Please try again when the Kaggle runtime is active."
- Qwen stays loaded between jobs (`BASIRA_KEEP_VLM_LOADED=true`). YOLO is rebuilt per job so tracker state never leaks between videos. Both fitting together on the two T4s has not been measured; set `BASIRA_KEEP_VLM_LOADED=false` to fall back to the original unload-after-every-job behaviour.
