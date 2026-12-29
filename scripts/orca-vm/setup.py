"""Prepare this worktree without starting a browser, server or login flow."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENV = ROOT / ".venv"


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("doubao2api requires Python 3.10 or newer")

    os.chdir(ROOT)
    python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)

    def run(*args):
        subprocess.run([str(python), "-m", *args], check=True)

    # Match the browser revision already present in the Docker image.
    run(
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "-c",
        "scripts/orca-vm/constraints.txt",
        "-e",
        ".[test]",
    )
    run("pip", "check")
    # BrowserClient already discovers installed Chrome and Edge on Windows.
    if os.name == "nt" and any(
        (Path(os.environ[folder]) / executable).is_file()
        for folder in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
        if os.getenv(folder)
        for executable in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe")
    ):
        return
    run("playwright", "install", "chromium")


if __name__ == "__main__":
    main()
