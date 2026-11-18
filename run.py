"""Run the ASL Citizen data preparation commands."""
import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

COMMANDS = {"prepare", "fetch", "extract"}
if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit("Usage: python run.py " + "|".join(sorted(COMMANDS)) + " [options]")
    command = sys.argv.pop(1).replace("-", "_")
    importlib.import_module("asl_pipeline." + command).main()
