"""Locations of files shared by the game and its Windows launcher."""

from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_DIR / "assets"
MODEL_PATH = PROJECT_DIR / "models" / "hand_landmarker.task"
