"""Crée un MP4 animé à partir des cartes synthétiques de démo."""
from pathlib import Path
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "samples" / "test_images"
OUTPUT = ROOT / "samples" / "backup_demo_mock.mp4"

def main():
    paths = sorted(INPUT.glob("*.png"))
    if len(paths) != 5:
        raise SystemExit("Les cinq cartes synthétiques sont nécessaires.")
    frames = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize((1280, 720))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 1280, 42), fill="#18324A")
        draw.text((28, 12), "DÉMO MOCK · ILLUSTRATION SYNTHÉTIQUE · PAS UN RÉSULTAT DE VISION", fill="white")
        frame = np.asarray(image)
        frames.extend([frame] * 60)
    imageio.mimsave(OUTPUT, frames, fps=30, codec="libx264", macro_block_size=16)
    print(f"Vidéo de secours mock créée : {OUTPUT}")

if __name__ == "__main__": main()
