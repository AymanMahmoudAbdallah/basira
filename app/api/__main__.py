"""Run the real API: `python -m app.api` (reads configuration from environment variables)."""

import os
from pathlib import Path

import uvicorn

from app.api.main import create_app
from app.api.settings import ApiSettings
from app.services.api_pipeline import BasiraPipelineRunner


def build_app():
    st = ApiSettings.from_env()
    runner = BasiraPipelineRunner(
        model_path=Path(os.environ.get("MODEL_PATH", "models/best.pt")),
        dataset_yaml_path=Path(os.environ.get("DATASET_YAML_PATH", "models/data.yaml")),
        storage_dir=st.storage_dir,
        max_video_size_mb=st.max_upload_mb,
        keep_vlm_loaded=st.keep_vlm_loaded,
    )
    return create_app(runner, st)


if __name__ == "__main__":
    uvicorn.run(
        build_app(),
        host=os.environ.get("BASIRA_HOST", "127.0.0.1"),
        port=int(os.environ.get("BASIRA_PORT", "8000")),
        log_level="info",
    )
