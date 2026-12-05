"""Phase 6 Preflight & Asset Discovery Script for Basira Video Understanding Engine.

Validates:
  1. Python, PyTorch/CUDA, GPU VRAM, Ultralytics, Transformers, Accelerate, BitsAndBytes, qwen-vl-utils, OpenCV.
  2. Asset discovery (project repo, best.pt, sample2.mp4, models/data.yaml) including /kaggle/input search.
  3. Strict non-mock configuration propagation (ALLOW_MOCK_FALLBACK=false, ALLOW_MOCK_VLM_FALLBACK=false).
  4. Video readability/metadata and data.yaml 20-class schema.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import BasiraConfig
from app.core.vlm_config import Phase2Config
from app.services.video_upload import extract_video_metadata
from app.utils.class_mapping import load_configured_class_names


EXPECTED_CLASS_COUNT = 20


def _pkg_version(name: str) -> Optional[str]:
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return None


def collect_environment_inventory() -> Dict[str, Any]:
    torch_ver = _pkg_version("torch")
    cuda_available = False
    cuda_version = None
    gpu_name = None
    vram_total_mb = None
    vram_free_mb = None

    if torch_ver is not None:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info()
            vram_free_mb = round(free_b / (1024 ** 2), 2)
            vram_total_mb = round(total_b / (1024 ** 2), 2)

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch_ver,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
        "ultralytics_version": _pkg_version("ultralytics"),
        "transformers_version": _pkg_version("transformers"),
        "accelerate_version": _pkg_version("accelerate"),
        "bitsandbytes_version": _pkg_version("bitsandbytes"),
        "qwen_vl_utils_version": _pkg_version("qwen_vl_utils"),
        "opencv_version": _pkg_version("cv2"),
        "pydantic_version": _pkg_version("pydantic"),
        "yaml_version": _pkg_version("yaml"),
    }


def discover_asset(
    explicit_path: Optional[str],
    filename: str,
    search_roots: List[Path],
) -> Dict[str, Any]:
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        return {
            "requested": explicit_path,
            "resolved": str(p) if p.exists() else None,
            "exists": p.exists(),
            "ambiguous": False,
            "candidates": [str(p)] if p.exists() else [],
        }

    matches: List[str] = []
    for root in search_roots:
        if not root.exists():
            continue
        for found in root.rglob(filename):
            if found.is_file():
                matches.append(str(found.resolve()))
    matches = sorted(set(matches))
    return {
        "requested": filename,
        "resolved": matches[0] if len(matches) == 1 else None,
        "exists": len(matches) > 0,
        "ambiguous": len(matches) > 1,
        "candidates": matches,
    }


def run_preflight(
    video_path: Optional[str] = None,
    model_path: Optional[str] = None,
    data_yaml: Optional[str] = None,
    output_dir: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
    require_gpu_stack: bool = True,
) -> Dict[str, Any]:
    os.environ["ALLOW_MOCK_FALLBACK"] = "false"
    os.environ["ALLOW_MOCK_VLM_FALLBACK"] = "false"

    env_info = collect_environment_inventory()
    roots = search_roots or [PROJECT_ROOT, Path("/kaggle/input"), Path("/kaggle/working")]

    resolved_yaml = data_yaml or str(PROJECT_ROOT / "models" / "data.yaml")
    assets = {
        "repo_root": {"resolved": str(PROJECT_ROOT), "exists": PROJECT_ROOT.exists()},
        "data_yaml": discover_asset(resolved_yaml, "data.yaml", roots),
        "best_pt": discover_asset(model_path, "best.pt", roots),
        "sample2_mp4": discover_asset(video_path, "sample2.mp4", roots),
    }

    p1_cfg = BasiraConfig(
        model_path=Path(assets["best_pt"]["resolved"] or (PROJECT_ROOT / "models" / "best.pt")),
        dataset_yaml_path=Path(assets["data_yaml"]["resolved"] or (PROJECT_ROOT / "models" / "data.yaml")),
        allow_mock_fallback=False,
    )
    p2_cfg = Phase2Config(allow_mock_vlm_fallback=False, vlm_quantization="4bit", sequential_gpu_offload=True)

    strict_mode = {
        "env_allow_mock_fallback": os.environ.get("ALLOW_MOCK_FALLBACK"),
        "env_allow_mock_vlm_fallback": os.environ.get("ALLOW_MOCK_VLM_FALLBACK"),
        "config_allow_mock_fallback": p1_cfg.allow_mock_fallback,
        "config_allow_mock_vlm_fallback": p2_cfg.allow_mock_vlm_fallback,
        "tracker_type": p1_cfg.tracker_type,
        "vlm_model_id": p2_cfg.vlm_model_id,
        "vlm_quantization": p2_cfg.vlm_quantization,
    }

    errors: List[str] = []
    if p1_cfg.allow_mock_fallback or p2_cfg.allow_mock_vlm_fallback:
        errors.append("Strict non-mock configuration failed to propagate.")

    if require_gpu_stack:
        for key in ("torch_version", "ultralytics_version", "transformers_version", "accelerate_version", "bitsandbytes_version", "qwen_vl_utils_version"):
            if not env_info.get(key):
                errors.append(f"Missing required GPU/VLM dependency: {key}")
        if not env_info.get("cuda_available"):
            errors.append("CUDA GPU is not available.")

    yaml_classes: Dict[int, str] = {}
    if assets["data_yaml"]["exists"] and assets["data_yaml"]["resolved"]:
        yaml_classes = load_configured_class_names(dataset_yaml_path=Path(assets["data_yaml"]["resolved"]))
        if len(yaml_classes) != EXPECTED_CLASS_COUNT:
            errors.append(f"Expected {EXPECTED_CLASS_COUNT} classes in data.yaml, found {len(yaml_classes)}.")
    else:
        errors.append("data.yaml not found or ambiguous.")

    video_meta = None
    if assets["sample2_mp4"]["exists"] and assets["sample2_mp4"]["resolved"]:
        try:
            video_meta = extract_video_metadata(Path(assets["sample2_mp4"]["resolved"])).dict()
        except Exception as exc:
            errors.append(f"Failed to read video metadata: {exc}")
    else:
        errors.append("Target video not found or ambiguous.")

    if not assets["best_pt"]["exists"] or not assets["best_pt"]["resolved"]:
        errors.append("YOLO checkpoint best.pt not found or ambiguous.")

    report = {
        "environment": env_info,
        "assets": assets,
        "strict_mode": strict_mode,
        "data_yaml_class_count": len(yaml_classes),
        "data_yaml_classes": {str(k): v for k, v in yaml_classes.items()},
        "video_metadata": video_meta,
        "errors": errors,
        "preflight_passed": len(errors) == 0,
    }

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
        (out_path / "model_inventory.json").write_text(
            json.dumps({"assets": assets, "strict_mode": strict_mode, "classes": report["data_yaml_classes"]}, indent=2),
            encoding="utf-8",
        )
        if video_meta is not None:
            (out_path / "video_metadata.json").write_text(json.dumps(video_meta, indent=2), encoding="utf-8")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Basira Phase 6 Kaggle Preflight & Asset Discovery")
    parser.add_argument("--video", type=str, default=None, help="Path to sample2.mp4")
    parser.add_argument("--model-path", type=str, default=None, help="Path to best.pt")
    parser.add_argument("--data-yaml", type=str, default=None, help="Path to models/data.yaml")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional directory to write preflight JSONs")
    parser.add_argument(
        "--allow-missing-gpu-deps",
        action="store_true",
        help="Check asset discovery and strict-mode propagation without failing on missing GPU/ML packages.",
    )
    args = parser.parse_args()

    report = run_preflight(
        video_path=args.video,
        model_path=args.model_path,
        data_yaml=args.data_yaml,
        output_dir=args.output_dir,
        require_gpu_stack=not args.allow_missing_gpu_deps,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["preflight_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
