"""Start SmartCut from a checkout or the code-only demo folder."""

import importlib.util
import os
import subprocess
import sys
import venv
from pathlib import Path


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Please run this command with Python 3.10 or newer, e.g. python3.12.")
    root = Path(__file__).resolve().parent
    if importlib.util.find_spec("numpy") is None:
        env = root / ".venv-demo"
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.exists():
            print("Creating a private Python environment for SmartCut…", flush=True)
            venv.create(env, with_pip=True)
        check = subprocess.run([python, "-c", "import numpy"], stderr=subprocess.DEVNULL)
        if check.returncode:
            subprocess.run(
                [python, "-m", "pip", "install", "--only-binary=:all:", "numpy>=1.24,<3"],
                check=True,
            )
        os.execv(python, [str(python), str(root / "run_demo.py"), *sys.argv[1:]])

    from smartcut.live import main as launch

    if "--data" not in sys.argv and not any(a.startswith("--data=") for a in sys.argv):
        sys.argv.extend(["--data", str(root / "data" / "processed")])
    launch()


if __name__ == "__main__":
    main()
