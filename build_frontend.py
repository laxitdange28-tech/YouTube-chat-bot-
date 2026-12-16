"""Prepare the static frontend with its separately deployed API URL."""

import os
import shutil
from pathlib import Path


ROOT = Path(__file__).parent
SOURCE = ROOT / "static"
OUTPUT = SOURCE / "dist"
api_url = os.environ.get("API_BASE_URL", "").strip().rstrip("/")
if not api_url.startswith(("https://", "http://")):
    raise SystemExit("Set API_BASE_URL to the deployed backend URL before building the frontend.")

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)
shutil.copytree(SOURCE, OUTPUT, ignore=shutil.ignore_patterns("dist", "__pycache__"))

index = OUTPUT / "index.html"
html = index.read_text(encoding="utf-8")
html = html.replace('href="/static/style.css"', 'href="/style.css"')
html = html.replace('src="/static/app.js"', 'src="/app.js"')
html = html.replace(
    '<script src="/app.js"></script>',
    '<script src="/config.js"></script><script src="/app.js"></script>',
)
index.write_text(html, encoding="utf-8")
(OUTPUT / "config.js").write_text(
    f"window.TUBEMIND_API_URL = {api_url!r};\n", encoding="utf-8"
)
