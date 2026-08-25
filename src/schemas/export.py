"""Export every Pydantic model to JSON Schema in data/schemas/.

Why bother, when the Python models are right there: the guide treats schemas as
first-class *artifacts*. A JSON Schema file is reviewable by someone who does
not read Python, diffable in a PR (so a field change is visible in review rather
than buried in a model file), and consumable by non-Python tooling.

Run: python -m src.schemas.export
"""

from __future__ import annotations

import json
from pathlib import Path

from src.schemas import PERSISTED_MODELS

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "schemas"


def export(out_dir: Path = OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for model in PERSISTED_MODELS:
        # snake_case filename from the CamelCase class name
        name = "".join(f"_{c.lower()}" if c.isupper() else c for c in model.__name__).lstrip("_")
        path = out_dir / f"{name}.schema.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2) + "\n")
        written.append(path)
    return written


if __name__ == "__main__":
    for p in export():
        print(f"wrote {p.relative_to(Path.cwd())}")
