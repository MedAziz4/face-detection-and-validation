"""Appelle la gateway mock sur les cinq fixtures et imprime les verdicts."""
from pathlib import Path
import requests

BASE = "http://127.0.0.1:8004"
SERVICES = {
    "detect": "http://127.0.0.1:8001/detect",
    "mask": "http://127.0.0.1:8002/predict",
    "head_cover": "http://127.0.0.1:8003/predict",
}

def main():
    paths = sorted(Path("samples/test_images").glob("*.png"))
    if len(paths) != 5:
        raise SystemExit("Il faut les cinq images synthétiques de samples/test_images.")
    print("DÉMO MOCK — fixtures graphiques synthétiques, aucun résultat de vision réel.")
    for path in paths:
        outputs = {}
        for service, url in SERVICES.items():
            with path.open("rb") as image:
                response = requests.post(url, files={"file": (path.name, image, "image/png")}, timeout=10)
            response.raise_for_status()
            outputs[service] = response.json()
        with path.open("rb") as image:
            response = requests.post(f"{BASE}/verify", files={"file": (path.name, image, "image/png")}, timeout=10)
        response.raise_for_status()
        result = response.json()
        print(f"{path.name}: detect={len(outputs['detect']['faces'])} visage(s), "
              f"mask={outputs['mask']['label']}, head_cover={outputs['head_cover']['label']} | " +
              (result["faces"][0]["verdict"] if result["faces"] else "no_face"))

if __name__ == "__main__": main()
