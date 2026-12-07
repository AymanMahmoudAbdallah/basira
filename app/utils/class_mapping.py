"""Dynamic class-name loader and resolver for Basira custom YOLO classes.

Never hardcodes COCO classes. Reads class mappings dynamically from:
1. Loaded YOLO `model.names` (authoritative when weights are loaded)
2. Dataset YAML (`data.yaml`, e.g., `names: {0: Person, ...}` or list format)
3. Plain text class-names file (one class name per line)
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml


def normalize_class_name(raw_name: str) -> str:
    cleaned = raw_name.strip().lower()
    cleaned = re.sub(r"[_\-]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned)


def load_class_names_from_yaml(yaml_path: Path) -> Dict[int, str]:
    """Loads `{class_id: class_name}` from a YOLO dataset `data.yaml`."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError(f"Invalid dataset YAML (missing 'names'): {yaml_path}")

    raw_names = data["names"]
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    raise ValueError(f"Unsupported 'names' type in {yaml_path}: {type(raw_names)}")


def load_class_names_from_txt(txt_path: Path) -> Dict[int, str]:
    """Loads `{class_id: class_name}` from a newline-delimited class list."""
    if not txt_path.exists():
        raise FileNotFoundError(f"Class names file not found: {txt_path}")
    lines = [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Class names file is empty: {txt_path}")
    return {idx: name for idx, name in enumerate(lines)}


def load_configured_class_names(
    dataset_yaml_path: Optional[Path] = None,
    class_names_path: Optional[Path] = None,
) -> Dict[int, str]:
    """Resolves class mapping from configured dataset YAML or class-names text file."""
    if dataset_yaml_path is not None and dataset_yaml_path.exists():
        return load_class_names_from_yaml(dataset_yaml_path)
    if class_names_path is not None and class_names_path.exists():
        return load_class_names_from_txt(class_names_path)
    raise FileNotFoundError(
        "No class mapping source found. Provide valid DATASET_YAML_PATH or CLASS_NAMES_PATH, "
        "or load a YOLO model with `model.names`."
    )



# Names that mean the same physical object across detector label vocabularies. Keys and
# values are normalize_class_name() output. Keep this small and honest: only pairs that are
# genuinely the same thing, never a guess that would silently pick the wrong class.
CLASS_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "mobile phone": ("cell phone", "cellphone", "phone"),
    "cellphone": ("cell phone", "mobile phone"),
    "phone": ("cell phone", "mobile phone"),
    "mobile": ("cell phone", "mobile phone"),
}

def resolve_target_class(user_input: str, model_names: Dict[int, str]) -> Tuple[int, str]:
    """Validates and resolves `user_input` against actual `model_names`.

    Returns `(class_id, canonical_class_name)` preserving the model's exact label casing.
    """
    if not user_input or not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("Target class cannot be empty.")
    if not model_names:
        raise ValueError("Model class mapping is empty.")

    norm_to_pair: Dict[str, Tuple[int, str]] = {
        normalize_class_name(str(name)): (int(idx), str(name))
        for idx, name in model_names.items()
    }
    norm_query = normalize_class_name(user_input)

    if norm_query in norm_to_pair:
        return norm_to_pair[norm_query]

    # Simple plural -> singular fallback against actual model classes
    candidates = []
    if norm_query.endswith("ies") and len(norm_query) > 3:
        candidates.append(norm_query[:-3] + "y")
    if norm_query.endswith("es") and len(norm_query) > 2:
        candidates.append(norm_query[:-2])
    if norm_query.endswith("s") and len(norm_query) > 1:
        candidates.append(norm_query[:-1])

    for cand in candidates:
        if cand in norm_to_pair:
            return norm_to_pair[cand]

    # Cross-vocabulary synonyms: the same object under a different label set. Consulted
    # only after exact and plural matching fail, so a model's own label always wins.
    for synonym in CLASS_SYNONYMS.get(norm_query, ()):
        if synonym in norm_to_pair:
            return norm_to_pair[synonym]

    suggestions = difflib.get_close_matches(norm_query, list(norm_to_pair.keys()), n=5, cutoff=0.45)
    pretty_sugg = [norm_to_pair[s][1] for s in suggestions]
    available = ", ".join(str(v) for _, v in sorted(model_names.items()))
    hint = f" Did you mean: {', '.join(pretty_sugg)}?" if pretty_sugg else ""
    raise ValueError(
        f"Unknown target class '{user_input}'.{hint} Supported classes: [{available}]"
    )
