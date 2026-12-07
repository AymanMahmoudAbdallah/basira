"""Start the Basira API and serve the page from the same process.

The repo root is resolved from this file's own location, not from the directory
the process happens to be launched in. Everything relative (frontend/, models/,
yolo11x.pt, the storage dir) then resolves from the repo root, and the page is
mounted from an absolute path, so launching this file from /content, from /, or
from anywhere else serves the same working app.
"""
import os
import pathlib
import sys

BASE = pathlib.Path(__file__).resolve().parent
os.chdir(BASE)
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from fastapi.staticfiles import StaticFiles  # noqa: E402
from app.api.main import create_app  # noqa: E402
from app.api.settings import ApiSettings  # noqa: E402
from app.services.api_pipeline import BasiraPipelineRunner  # noqa: E402
import uvicorn  # noqa: E402

FRONTEND = BASE / "frontend"
if not FRONTEND.is_dir():
    raise SystemExit("frontend directory is missing at %s; refusing to start" % FRONTEND)
print("serving the page from %s (%d entries); working directory %s"
      % (FRONTEND, len(list(FRONTEND.iterdir())), os.getcwd()), flush=True)


class Runner(BasiraPipelineRunner):
    # Same thresholds the measured runs used (the shipped defaults are 0.40 / 0.12 / 0.50).
    def _p1_kwargs(self):
        kw = super()._p1_kwargs()
        kw.update(track_high_thresh=0.25, track_low_thresh=0.05, new_track_thresh=0.25,
                  tiled_detection=True, tile_grid=2, tile_overlap=0.25)
        return kw


st = ApiSettings.from_env()
runner = Runner(model_path=pathlib.Path(os.environ.get("MODEL_PATH", "yolo11x.pt")),
                dataset_yaml_path=pathlib.Path("models/data.yaml"),
                storage_dir=st.storage_dir,
                max_video_size_mb=st.max_upload_mb,
                keep_vlm_loaded=st.keep_vlm_loaded)
app = create_app(runner, st)
app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="static")
uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level="info")
