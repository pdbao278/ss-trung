from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent


def wait_for_backend(
    health_url: str,
    process: subprocess.Popen[bytes],
    timeout_seconds: float = 60.0,
) -> None:
    """Chờ FastAPI backend khởi động xong và phản hồi /health trước khi mở Web UI."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            raise RuntimeError(f"FastAPI backend dừng sớm với mã lỗi {exit_code}.")
        try:
            resp = httpx.get(health_url, timeout=1.0)
            if resp.status_code == 200:
                return
        except httpx.RequestError:
            pass
        time.sleep(0.5)
    raise TimeoutError(
        f"FastAPI backend không sẵn sàng tại {health_url} sau {timeout_seconds:.0f} giây."
    )


def stop_process(process: subprocess.Popen[bytes]) -> None:
    """Dừng tiến trình con an toàn khi thoát."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> int:
    """Khởi chạy đồng thời FastAPI backend và giao diện Streamlit từ một lệnh duy nhất."""
    parser = argparse.ArgumentParser(
        description="Khởi chạy cả FastAPI backend và giao diện Web Streamlit."
    )
    parser.add_argument("--api-host", default="127.0.0.1", help="Host chạy FastAPI.")
    parser.add_argument("--api-port", type=int, default=8000, help="Port chạy FastAPI.")
    parser.add_argument("--ui-port", type=int, default=8501, help="Port chạy Streamlit.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Thời gian chờ tối đa (giây) để backend sẵn sàng.",
    )
    args = parser.parse_args()

    api_url = f"http://{args.api_host}:{args.api_port}"
    health_url = f"{api_url}/health"

    api_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "api.main:app",
        "--host",
        args.api_host,
        "--port",
        str(args.api_port),
    ]
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT_DIR / "app" / "demo.py"),
        "--server.port",
        str(args.ui_port),
    ]

    env = os.environ.copy()
    env["VIQP_API_URL"] = api_url

    print(f"Đang khởi động FastAPI backend tại {api_url} ...", flush=True)
    api_proc = subprocess.Popen(api_cmd, cwd=ROOT_DIR, env=env)
    try:
        wait_for_backend(health_url, api_proc, timeout_seconds=args.timeout)
        print(
            f"Backend đã sẵn sàng. Đang mở giao diện Web tại http://localhost:{args.ui_port} ...",
            flush=True,
        )
        completed = subprocess.run(ui_cmd, cwd=ROOT_DIR, env=env)
        return int(completed.returncode)
    except KeyboardInterrupt:
        print("\nĐang dừng dịch vụ Web & API...", flush=True)
        return 0
    finally:
        stop_process(api_proc)
        print("Đã tắt sạch FastAPI backend.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
