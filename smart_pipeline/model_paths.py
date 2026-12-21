from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
DETECTOR = WORKSPACE / "phase2/visual_v5_0/experiment_a/results/yolo26m_v50_a/weights/best.pt"
ORIENTATION = WORKSPACE / "phase2/orientation_v3/download/orientation_v3/best.pt"
