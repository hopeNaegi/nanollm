"""Create a fresh directory for two 16-layer training runs without touching the archived runs."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, "-B", "-u", str(script), *args], check=True)


def main():
    target = ROOT / "replay"
    target.mkdir(exist_ok=False)
    for script in ("compare.py", "plot.py"):
        shutil.copy2(ROOT / script, target / script)
    folder = target / "code"
    shutil.copytree(ROOT / "code", folder, ignore=shutil.ignore_patterns("log", "__pycache__"))
    for mode in ("pre", "post"):
        run(folder / "record.py", mode)
    run(folder / "check_saved.py")
    run(target / "compare.py")
    run(target / "plot.py")
    print("New runs and comparison charts:", target)


if __name__ == "__main__":
    main()
