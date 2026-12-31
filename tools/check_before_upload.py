"""Check that no private key or oversized file is about to go to GitHub.

Run after `git add .`:   python tools/check_before_upload.py
It never prints your key.
"""
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECRETS = ROOT / ".streamlit" / "secrets.toml"
NEEDED = ["README.md", "app.py", "src/fetch.py", "models/model.pth", "models/model_haze.pth",
          "notebooks/train.ipynb", "notebooks/train_haze.ipynb", "confusion_matrix.png", "docs/timeline.png"]

listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
files = [name for name in listed.split("\0") if name]
if not files:
    raise SystemExit("Nothing is staged yet. Run: git add .")

problems = []
values = []
if SECRETS.exists():
    values = [str(v).encode() for v in tomllib.loads(SECRETS.read_text()).values() if len(str(v)) >= 8]
else:
    print("Note: .streamlit/secrets.toml was not found, so key values could not be searched for.")

for name in files:
    if name == ".streamlit/secrets.toml":
        problems.append("Your private key file is staged: .streamlit/secrets.toml")
        continue
    # Read the staged copy, because that is what would be uploaded.
    content = subprocess.run(["git", "show", f":{name}"], cwd=ROOT, capture_output=True).stdout
    if any(value in content for value in values):
        problems.append(f"Your key is inside: {name}")
    if len(content) > 95_000_000:
        problems.append(f"Too big for GitHub (over 95 MB): {name}")
    if name.startswith((".venv/", "venv/", "data/")):
        problems.append(f"Should not be uploaded: {name}")
        break
problems += [f"Missing: {name}" for name in NEEDED if name not in files]

if problems:
    print("STOP. Do not upload yet:")
    for problem in problems:
        print("  -", problem)
    raise SystemExit(1)
print(f"Safe to upload: {len(files)} files, no key found.")
