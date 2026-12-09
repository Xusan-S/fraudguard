"""One command from a fresh clone to the running app (macOS, Linux, Windows).

    ./start.sh            # macOS / Linux        start.bat           # Windows
    ./start.sh --demo     # + the step-by-step demo presentation in a browser
    python start.py ...   # the same, if Python 3.11-3.13 is already on PATH

What it does, each step only when needed (a second run starts in seconds):
  1. .venv with Python 3.11-3.13 (the pinned torch/pandas have no wheels for other versions)
  2. pip install -r requirements.txt (again only if the file changed)
  3. data/v2 (python -m simulator.generate): the demo clients and attacks come from it
  4. --demo: playwright + Chromium (requirements-demo.txt)
  5. starts the app at http://127.0.0.1:8000 and opens the browser
     (--demo: tests/demo_presentation.py starts the app and drives the browser itself)

Options: --demo, --port N (default 8000), --no-browser, --reinstall (recreate .venv).
Standard library only: it runs before anything is installed.
"""
import argparse
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
WINDOWS = os.name == "nt"
VPY = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")
SUPPORTED = ((3, 11), (3, 13))  # torch 2.8.0 and pandas 3.1.2 wheels


def say(msg):
    print(f"\n==> {msg}", flush=True)


def run(*cmd, **kw):
    print("   $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, **kw)


def version_ok(v):
    return SUPPORTED[0] <= tuple(v[:2]) <= SUPPORTED[1]


def venv_version():
    try:
        out = subprocess.run([str(VPY), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                             capture_output=True, text=True, check=True).stdout.split()
        return tuple(int(x) for x in out)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def stamp_ok(name, *files):
    """True if `files` did not change since the last successful install named `name`."""
    digest = hashlib.sha256(b"".join((ROOT / f).read_bytes() for f in files)).hexdigest()
    marker = VENV / f".installed-{name}"
    return marker.exists() and marker.read_text() == digest, marker, digest


def ensure_venv(reinstall):
    if reinstall and VENV.exists():
        say("Removing .venv (--reinstall)")
        shutil.rmtree(VENV)
    if VENV.exists() and not version_ok(venv_version() or (0, 0)):
        say(f".venv has an unsupported or broken Python {venv_version()}, recreating it")
        shutil.rmtree(VENV)
    if not VENV.exists():
        say(f"Creating .venv with Python {sys.version.split()[0]}")
        venv.create(VENV, with_pip=True)


def ensure_packages(name, req, after=None):
    ok, marker, digest = stamp_ok(name, req)
    if ok:
        return
    say(f"Installing {req} (the first time takes a few minutes: torch is large)")
    run(VPY, "-m", "pip", "install", "--disable-pip-version-check", "-q", "--upgrade", "pip")
    run(VPY, "-m", "pip", "install", "--disable-pip-version-check", "-r", req)
    if after:
        after()
    marker.write_text(digest)


def ensure_data():
    folder = ROOT / "data" / "v2"
    if (folder / "transactions.parquet").exists() and (folder / "splits.json").exists():
        return
    say("Generating the data: data/v2 (same seed for everyone, about a minute)")
    run(VPY, "-m", "simulator.generate")


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def open_when_ready(url, port):
    for _ in range(240):
        if port_open(port):
            webbrowser.open(url)
            return
        time.sleep(0.5)


def main():
    p = argparse.ArgumentParser(description="FraudGuard: install everything and start the app")
    p.add_argument("--demo", action="store_true", help="run the step-by-step demo presentation")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser (app only)")
    p.add_argument("--reinstall", action="store_true", help="recreate .venv from scratch")
    a = p.parse_args()

    if not version_ok(sys.version_info):
        sys.exit(f"Python {SUPPORTED[0][0]}.{SUPPORTED[0][1]}-{SUPPORTED[1][0]}.{SUPPORTED[1][1]} is needed, "
                 f"this is {sys.version.split()[0]}. Use start.sh / start.bat: they find or install one.")
    os.chdir(ROOT)

    ensure_venv(a.reinstall)
    ensure_packages("main", "requirements.txt")
    ensure_data()
    url = f"http://127.0.0.1:{a.port}"

    if a.demo:
        ensure_packages("demo", "requirements-demo.txt",
                        after=lambda: run(VPY, "-m", "playwright", "install", "chromium"))
        say(f"Demo presentation (it starts the app at {url}). Close the browser window or press Ctrl+C to stop.")
        cmd = [str(VPY), "-m", "tests.demo_presentation", "--url", url]
    else:
        if port_open(a.port):
            sys.exit(f"Port {a.port} is busy: is the app already running? Open {url} or use --port 8001.")
        say(f"Starting the app: {url}  (Ctrl+C to stop)")
        if not a.no_browser:
            threading.Thread(target=open_when_ready, args=(url, a.port), daemon=True).start()
        cmd = [str(VPY), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(a.port)]
    try:
        sys.exit(subprocess.call(cmd, cwd=ROOT))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nA step failed (exit code {e.returncode}): see the output above. "
                 f"Run again with --reinstall to start from a clean .venv.")
