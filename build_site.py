"""Build a static Vercel deployment containing only the browser assets."""
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
subprocess.run([sys.executable, "build.py"], cwd=root, check=True)
out = root / "dist"
out.mkdir(exist_ok=True)
for name in ("index.html", "exoplanet.css", "font.css", "DM-Sans-OFL.txt",
             "benchmark.js", "catalog.js", "neural.js", "orbit.js"):
    shutil.copyfile(root / name, out / name)
