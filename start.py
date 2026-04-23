#!/usr/bin/env python3
"""
VeritasAI — Local Deployment Launcher
Run this script to install dependencies and start the server.

Usage:
    python start.py
"""

import subprocess, sys, os, time, webbrowser
from pathlib import Path

DEPLOY_DIR = Path(__file__).parent / "deploy"
PORT       = 8000
URL        = f"http://localhost:{PORT}"

REQUIRED = ["fastapi", "uvicorn", "pydantic", "numpy", "python-multipart"]

def green(s):  return f"\033[92m{s}\033[0m"
def red(s):    return f"\033[91m{s}\033[0m"
def yellow(s): return f"\033[93m{s}\033[0m"
def bold(s):   return f"\033[1m{s}\033[0m"

def install_deps():
    print(bold("\n📦 Checking dependencies..."))
    missing = []
    for pkg in REQUIRED:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"  Installing: {', '.join(missing)}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", *missing, "-q"],
            stdout=subprocess.DEVNULL
        )
        print(green("  ✅ Dependencies installed"))
    else:
        print(green("  ✅ All dependencies present"))

def check_checkpoint():
    ckpt = Path(__file__).parent / "project" / "outputs" / "checkpoints" / "best_model.pt"
    if ckpt.exists():
        print(green(f"  ✅ Neural model checkpoint found → {ckpt}"))
        print(green("     Engine: NEURAL (QuadStream 4-stream model)"))
    else:
        print(yellow("  ⚠️  No trained checkpoint found"))
        print(yellow("     Engine: RULE-BASED (signal-based predictor)"))
        print(yellow("     To enable neural mode: python run_pipeline.py --phase train"))

def start():
    install_deps()

    print(bold("\n🔍 Model status:"))
    check_checkpoint()

    print(bold(f"\n🚀 Starting VeritasAI on {URL}"))
    print(f"   Frontend : {URL}")
    print(f"   API docs : {URL}/docs")
    print(f"   Health   : {URL}/health")
    print(f"\n   Press Ctrl+C to stop\n")
    print("─" * 50)

    # Give browser time to open after server starts
    def open_browser():
        time.sleep(2)
        webbrowser.open(URL)

    import threading
    t = threading.Thread(target=open_browser, daemon=True)
    t.start()

    os.chdir(DEPLOY_DIR)
    subprocess.run([
        sys.executable, "-m", "uvicorn", "main:app",
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--reload",
        "--log-level", "info",
    ])

if __name__ == "__main__":
    try:
        start()
    except KeyboardInterrupt:
        print(f"\n{bold('Stopped.')} Goodbye.")
