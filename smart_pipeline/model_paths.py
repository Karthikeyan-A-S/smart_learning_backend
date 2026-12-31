from pathlib import Path

MODELS = Path(__file__).resolve().parent / "models"
DETECTOR = MODELS / "detector.pt"
ORIENTATION = MODELS / "orientation.pt"
