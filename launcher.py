"""Standard-library Windows setup/launcher; safe to rerun without erasing packages."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
IMPORTS = ("numpy", "scipy", "pandas", "matplotlib", "google.protobuf", "streamlit",
           "soundfile", "noisereduce", "faster_whisper", "onnxruntime", "av")


def repair_environment():
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or newer is required. Python 3.13 is recommended.")
    print("Preparing local environment (existing packages are preserved)...", flush=True)
    if PYTHON.is_file():
        # Never recreate an existing interpreter: Windows may have it open already.
        cfg = ROOT / ".venv" / "pyvenv.cfg"
        lines = cfg.read_text(encoding="utf-8-sig").splitlines()
        found = False
        for i, line in enumerate(lines):
            if line.strip().startswith("include-system-site-packages"):
                lines[i] = "include-system-site-packages = true"
                found = True
        if not found: lines.append("include-system-site-packages = true")
        updated = "\n".join(lines) + "\n"
        if cfg.read_text(encoding="utf-8-sig") != updated:
            cfg.write_text(updated, encoding="utf-8")
    else:
        base = getattr(sys, "_base_executable", sys.executable)
        subprocess.run([base, "-m", "venv", "--system-site-packages", str(ROOT / ".venv")], check=True)


def dependency_errors():
    if not PYTHON.is_file():
        return ["Local environment has not been created."]
    code = '''import importlib,json
errors=[]
for name in %r:
    try: importlib.import_module(name)
    except Exception as exc: errors.append(name+": "+type(exc).__name__+": "+str(exc))
print(json.dumps(errors))
''' % (IMPORTS,)
    proc = subprocess.run([str(PYTHON), "-c", code], cwd=ROOT, text=True, capture_output=True)
    if proc.returncode:
        return [(proc.stderr or proc.stdout).strip() or "Python dependency check failed."]
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return ["Could not read dependency diagnostics: " + proc.stdout[-500:]]


def setup():
    repair_environment()
    print("Checking installed libraries...", flush=True)
    errors = dependency_errors()
    if errors:
        print("Installing missing dependencies. Internet may be needed...", flush=True)
        requirement = ROOT / "requirements.txt"
        subprocess.run([str(PYTHON), "-m", "pip", "install", "-r", str(requirement),
                        "--disable-pip-version-check"], cwd=ROOT, check=True)
        errors = dependency_errors()
    if errors:
        raise RuntimeError("Dependency problems:\n" + "\n".join(errors))
    print("Setup complete. Double-click Run_Project.bat to open the application.", flush=True)


def health(url):
    try:
        # Loopback must bypass HTTP proxy settings; the dashboard is on this PC.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/_stcore/health", timeout=2) as response:
            return response.status == 200 and response.read().strip() == b"ok"
    except (OSError, ValueError):
        return False


def choose_port():
    for port in range(8501, 8511):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("Ports 8501-8510 are busy. Close an old project window and try again.")


def run(no_browser=False, ready_file=None):
    # Repair the old setup's missing shared-library setting without reinstalling.
    repair_environment()
    print("Checking installed libraries...", flush=True)
    errors = dependency_errors()
    if errors:
        raise RuntimeError("Run Setup_Project.bat first. Missing/broken dependencies:\n" + "\n".join(errors))
    port = choose_port()
    url = f"http://127.0.0.1:{port}"
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    log_path = runtime / "server.log"
    command = [str(PYTHON), "-m", "streamlit", "run", str(ROOT / "app.py"),
               "--server.address", "127.0.0.1", "--server.port", str(port),
               "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    print("Starting application. Please keep this window open...", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("The web server exited. Details:\n" + log_path.read_text(encoding="utf-8", errors="replace")[-5000:])
                if health(url): break
                time.sleep(.4)
            else:
                raise RuntimeError(f"Server did not become ready. See {log_path}")
            (runtime / "server.json").write_text(json.dumps({"url": url, "pid": proc.pid}), encoding="utf-8")
            if ready_file:
                Path(ready_file).write_text(json.dumps({"url":url,"pid":proc.pid}),encoding="utf-8")
            print(f"\nREADY: {url}\nClose this window or press Ctrl+C to stop the project.\n", flush=True)
            if not no_browser:
                try:
                    if not webbrowser.open(url, new=2):
                        print("Copy the READY address into your browser.", flush=True)
                except webbrowser.Error:
                    print("Copy the READY address into your browser.", flush=True)
            proc.wait()
        except KeyboardInterrupt:
            print("\nStopping project...", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()


def main():
    parser = argparse.ArgumentParser(description="Setup, check, or run Call Closure Auditor")
    parser.add_argument("command", choices=["setup", "check", "run"])
    parser.add_argument("--no-browser", action="store_true", help="For automated verification only")
    parser.add_argument("--ready-file", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    try:
        if args.command == "setup": setup()
        elif args.command == "check":
            errors = dependency_errors()
            if errors: raise RuntimeError("\n".join(errors))
            print("All application dependencies load successfully.")
        else: run(args.no_browser, args.ready_file)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
