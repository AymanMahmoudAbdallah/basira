"""Static validation of the GitHub Pages site (runs in CI before deploy and locally).
Checks required files, relative asset paths, config.json shape, and that no secret-looking
value or forbidden tunnel reference is shipped. Exit code 1 on any failure."""
import json, re, sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "frontend")
errors = []
for name in ("index.html", "app.js", "styles.css", "config.json", ".nojekyll"):
    if not (root / name).is_file():
        errors.append(f"missing {name}")
if not errors:
    html = (root / "index.html").read_text(encoding="utf-8")
    for m in re.finditer(r'(?:src|href)="([^"]+)"', html):
        u = m.group(1)
        if u.startswith(("data:", "#", "http://", "https://", "mailto:")):
            continue
        if u.startswith("/"):
            errors.append(f"root-absolute path breaks GitHub project pages: {u}")
        elif not (root / u).exists():
            errors.append(f"referenced file not found: {u}")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if "apiBaseUrl" not in cfg:
        errors.append("config.json needs apiBaseUrl")
    if re.search(r"token|secret|password", json.dumps({k: v for k, v in cfg.items() if k != "note"}), re.I):
        errors.append("config.json must not contain credentials")
    for f in root.rglob("*"):
        if f.is_file() and f.suffix in (".js", ".html", ".json", ".css"):
            t = f.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"ng" r"rok", t, re.I):
                errors.append(f"forbidden tunnel reference in {f}")
            if re.search(r"fetch\(\s*[\"']/(?!/)", t):
                errors.append(f"root-absolute fetch in {f}")
            if f.suffix != ".html" and re.search(r"trycloudflare\.com", t):
                errors.append(f"hardcoded tunnel URL in {f}")
if errors:
    print("FRONTEND VALIDATION FAILED"); [print(" -", e) for e in errors]; sys.exit(1)
print("Frontend validation passed:", root)
