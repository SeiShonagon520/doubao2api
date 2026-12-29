:; exec python3 "$(dirname "$0")/workspace.py" "$@"
@echo off
python "%~dp0workspace.py" %*
