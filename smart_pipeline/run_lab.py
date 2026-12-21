"""Run from any working directory with the smart_pipeline Python environment."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
INPUT_PATH = Path.home() / "Downloads/Expt_1.pdf"
OUTPUT_PATH = ROOT / "examples/pdf_lesson"
sys.path.insert(0, str(ROOT.parent / "smart-learning-backend"))
from app.services.lab_lessons import build_lessons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", type=Path, default=INPUT_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--evidence-only", action="store_true")
    args = parser.parse_args()
    result = build_lessons(args.pdf, args.out, evidence_only=args.evidence_only)
    path = args.out / ("evidence.json" if args.evidence_only else "lessons.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(path.resolve())
