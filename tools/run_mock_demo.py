"""Démarre les mocks, vérifie leurs health checks, joue la démo puis les arrête."""
from __future__ import annotations
import subprocess, sys, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
SERVICES = [
    ("mocks.services:detect_app", 8001),
    ("mocks.services:mask_app", 8002),
    ("mocks.services:head_app", 8003),
    ("mocks.services:gateway_app", 8004),
]

def main():
    processes = []
    try:
        for app, port in SERVICES:
            processes.append(subprocess.Popen([sys.executable, "-m", "uvicorn", app,
                "--host", "127.0.0.1", "--port", str(port)], cwd=ROOT,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        deadline = time.monotonic() + 20
        pending = {port for _, port in SERVICES}
        while pending and time.monotonic() < deadline:
            for port in tuple(pending):
                try:
                    r = requests.get(f"http://127.0.0.1:{port}/health", timeout=.5)
                    if r.ok: pending.remove(port)
                except requests.RequestException:
                    pass
            time.sleep(.25)
        if pending:
            raise SystemExit(f"Mocks non prêts sur ports: {sorted(pending)}")
        print("Quatre health checks : OK")
        subprocess.run([sys.executable, "demo.py"], cwd=ROOT, check=True)
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.kill()

if __name__ == "__main__": main()
