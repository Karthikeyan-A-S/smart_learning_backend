"""Run the circuit pipeline after editing the two paths below."""
from pathlib import Path
import subprocess

# Use absolute paths or paths relative to this file. OUTPUT_PATH is a folder.
INPUT_PATH = r"examples/forward_bias/image.png"
OUTPUT_PATH = r"examples/forward_bias"


def main():
    pipeline = Path(__file__).resolve().parent
    python = pipeline / ".venv" / "Scripts" / "python.exe"
    image = (pipeline / INPUT_PATH).resolve()
    output = (pipeline / OUTPUT_PATH).resolve()
    if not image.is_file():
        raise SystemExit(f"Check INPUT_PATH. Image file not found: {image}")
    if not python.is_file():
        raise SystemExit(f"Pipeline environment missing. See {pipeline / 'README.md'}")
    print(f"Output folder: {output}", flush=True)
    return subprocess.run([python, pipeline / "pipeline.py", image, "--out", output]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
