"""Desktop application launcher for DocScanner using PyWebView."""

from __future__ import annotations

import atexit
import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_LLM_MODEL = "qwen2.5:1.5b"
APP_TITLE = "DocScanner — AI-Powered Document Assistant"
MUTEX_NAME = "Global\\DocScannerSingleInstanceMutex"
ERROR_ALREADY_EXISTS = 183


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def get_resource_root() -> Path:
    """Return the root directory containing bundled app.py and assets."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


def get_writable_data_dir() -> Path:
    """Return a writable directory for uploads, ChromaDB, and logs."""
    if not is_frozen():
        data_dir = Path(__file__).resolve().parent / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir

    exe_data_dir = Path(sys.executable).resolve().parent / "data"
    try:
        exe_data_dir.mkdir(parents=True, exist_ok=True)
        probe = exe_data_dir / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return exe_data_dir
    except OSError:
        local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        fallback = local_app_data / "DocScanner" / "data"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def get_log_path() -> Path:
    """Return the persistent log path in %LOCALAPPDATA%\\DocScanner\\logs\\docscanner.log."""
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    log_dir = local_app_data / "DocScanner" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "docscanner.log"


def get_model_cache_dir() -> Path:
    """Return the persistent model cache path in %LOCALAPPDATA%\\DocScanner\\models."""
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    model_dir = local_app_data / "DocScanner" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


def ensure_stdio_streams(log_path: Path) -> None:
    """Redirect None stdout/stderr in windowed PyInstaller builds to a log file."""
    if sys.stdout is None or sys.stderr is None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_handle
        if sys.stderr is None:
            sys.stderr = log_handle


def show_message(title: str, message: str, is_error: bool = True) -> None:
    """Display a native Windows message box."""
    flags = 0x10 if is_error else 0x40  # MB_ICONERROR : MB_ICONINFORMATION
    try:
        ctypes.windll.user32.MessageBoxW(None, message, title, flags)
    except Exception:
        print(f"[{title}] {message}", file=sys.stderr)


def acquire_single_instance_mutex():
    """Acquire a Windows named mutex to prevent multiple DocScanner instances."""
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        return None
    if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return None
    return handle


def check_ollama_and_model(
    base_url: str = DEFAULT_OLLAMA_URL,
    model_name: str = DEFAULT_LLM_MODEL,
) -> tuple[bool, str]:
    """Verify Ollama is running and the required Qwen2.5 1.5B model is available."""
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(tags_url, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, OSError):
        return (
            False,
            "Ollama is not running or not installed.\n\n"
            "DocScanner requires Ollama to run the local AI model.\n\n"
            "1. Install Ollama from: https://ollama.com/download\n"
            "2. Start Ollama (open the Ollama app or run 'ollama serve')\n"
            f"3. Download the model: ollama pull {model_name}\n\n"
            "Then open DocScanner again.",
        )
    except Exception as exc:
        return False, f"Failed to check Ollama status:\n{exc}"

    models = payload.get("models", [])
    available_names = [m.get("name", "") for m in models if isinstance(m, dict)]
    model_base = model_name.split(":")[0]
    found = any(
        name == model_name or name.startswith(model_name) or name.split(":")[0] == model_base
        for name in available_names
    )
    if not found:
        return (
            False,
            f"The required model '{model_name}' is missing in Ollama.\n\n"
            "Open Command Prompt or PowerShell and run:\n"
            f"  ollama pull {model_name}\n\n"
            "Once the download finishes, open DocScanner again.",
        )

    return True, "Ready"


def find_free_port() -> int:
    """Find an available localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_streamlit_server(port: int) -> None:
    """Entry point for the background Streamlit server subprocess."""
    resource_root = get_resource_root()
    app_path = resource_root / "app.py"
    os.chdir(resource_root)

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--global.developmentMode",
        "false",
    ]
    sys.exit(stcli.main())


def start_streamlit_subprocess(port: int, data_dir: Path, log_path: Path) -> subprocess.Popen:
    """Launch Streamlit in the background without opening a console or browser."""
    env = os.environ.copy()
    env["DOCSCANNER_DATA_DIR"] = str(data_dir)
    model_cache_dir = str(get_model_cache_dir())
    env["DOCSCANNER_MODEL_DIR"] = model_cache_dir
    env.setdefault("HF_HOME", model_cache_dir)
    env.setdefault("SENTENCE_TRANSFORMERS_HOME", model_cache_dir)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_HEADLESS"] = "true"

    if is_frozen():
        cmd = [sys.executable, "--run-server", str(port)]
    else:
        app_path = get_resource_root() / "app.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
            "--global.developmentMode",
            "false",
        ]

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    log_handle = log_path.open("a", encoding="utf-8")

    try:
        return subprocess.Popen(
            cmd,
            cwd=str(get_resource_root()),
            env=env,
            stdout=log_handle,
            stderr=log_handle,
            creationflags=creationflags,
        )
    finally:
        log_handle.close()


def wait_for_server(port: int, proc: subprocess.Popen, timeout_seconds: int = 60) -> tuple[bool, str]:
    """Poll the local Streamlit health endpoint until it responds or exits."""
    health_url = f"http://127.0.0.1:{port}/_stcore/health"
    root_url = f"http://127.0.0.1:{port}/"
    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            return False, f"Streamlit backend exited unexpectedly with code {exit_code}."

        for url in (health_url, root_url):
            try:
                with urlopen(url, timeout=1.5) as resp:
                    if resp.status == 200:
                        return True, "Ready"
            except Exception:
                pass

        time.sleep(0.35)

    return False, f"Timed out after {timeout_seconds}s waiting for the DocScanner backend to start."


def terminate_process_tree(proc: subprocess.Popen | None) -> None:
    """Cleanly shut down the Streamlit subprocess and any child processes."""
    if proc is None or proc.poll() is not None:
        return

    try:
        proc.terminate()
        proc.wait(timeout=4)
    except Exception:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
        except Exception:
            proc.kill()


def main() -> int:
    """Launch DocScanner desktop window."""
    data_dir = get_writable_data_dir()
    log_path = get_log_path()
    ensure_stdio_streams(log_path)

    # Internal mode used by frozen executable to run Streamlit in a subprocess.
    if len(sys.argv) >= 3 and sys.argv[1] == "--run-server":
        run_streamlit_server(int(sys.argv[2]))
        return 0

    mutex_handle = acquire_single_instance_mutex()
    if mutex_handle is None:
        show_message(
            "DocScanner",
            "DocScanner is already running.",
            is_error=False,
        )
        return 0

    ok, ollama_msg = check_ollama_and_model()
    if not ok:
        show_message("DocScanner — Ollama Required", ollama_msg, is_error=True)
        return 1

    port = find_free_port()
    server_proc: subprocess.Popen | None = None

    try:
        server_proc = start_streamlit_subprocess(port, data_dir=data_dir, log_path=log_path)
        atexit.register(terminate_process_tree, server_proc)

        ready, wait_msg = wait_for_server(port, server_proc, timeout_seconds=60)
        if not ready:
            terminate_process_tree(server_proc)
            show_message(
                "DocScanner — Startup Error",
                f"Could not start the DocScanner backend.\n\n{wait_msg}\n\n"
                f"See log for details:\n{log_path}",
                is_error=True,
            )
            return 1

        import webview

        icon_path = get_resource_root() / "assets" / "docscanner.ico"
        window = webview.create_window(
            title=APP_TITLE,
            url=f"http://127.0.0.1:{port}",
            width=1100,
            height=780,
            min_size=(800, 600),
        )

        def on_closed() -> None:
            terminate_process_tree(server_proc)

        window.events.closed += on_closed

        start_kwargs = {}
        if icon_path.exists():
            start_kwargs["icon"] = str(icon_path)

        webview.start(**start_kwargs)
    finally:
        terminate_process_tree(server_proc)
        if mutex_handle:
            ctypes.windll.kernel32.CloseHandle(mutex_handle)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
