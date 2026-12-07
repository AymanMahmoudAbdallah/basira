import os, pathlib
from fastapi.staticfiles import StaticFiles
from app.api.main import create_app
from app.api.settings import ApiSettings
from app.services.api_pipeline import BasiraPipelineRunner
import uvicorn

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
app.mount("/", StaticFiles(directory="frontend", html=True), name="static")
uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level="info")
