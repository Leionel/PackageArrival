"""本地一键将项目代码打包（POSIX 正斜杠路径）上传到 Colab 会话并解压到 /content/work_f4/（自动适配直连/系统代理 + 重试）。"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import time
import zipfile


def build_colab_env() -> dict[str, str]:
    env = os.environ.copy()
    use_proxy = False
    proxy_server = ""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
            if int(enabled) == 1:
                proxy_server, _ = winreg.QueryValueEx(key, "ProxyServer")
                use_proxy = bool(proxy_server)
    except Exception:
        pass

    if use_proxy and proxy_server:
        p = proxy_server if "://" in proxy_server else f"http://{proxy_server}"
        env["HTTP_PROXY"] = p
        env["HTTPS_PROXY"] = p
        env["http_proxy"] = p
        env["https_proxy"] = p
    else:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env.pop(k, None)
    return env


def run_retry(cmd: list[str], env: dict[str, str], retries: int = 4) -> None:
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(cmd, env=env, check=False, timeout=55)
            if proc.returncode == 0:
                return
            print(f"[SYNC WARN] attempt {attempt}/{retries} failed (rc={proc.returncode}): {' '.join(cmd)}")
        except subprocess.TimeoutExpired:
            print(f"[SYNC WARN] attempt {attempt}/{retries} timed out (55s): {' '.join(cmd)}")
        if attempt < retries:
            time.sleep(3 * attempt)
    raise SystemExit(f"[SYNC FAIL] Command failed after {retries} attempts: {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="shein-f4")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    bundle = root / "artifacts" / "code_bundle.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(root / ".gitignore", ".gitignore")
        count += 1
        for folder in ["configs", "src", "tools", "scripts", "tests"]:
            d = root / folder
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".sh"} and "__pycache__" not in p.parts:
                    arc = p.relative_to(root).as_posix()
                    if p.suffix == ".sh":
                        zf.writestr(arc, p.read_bytes().replace(b"\r\n", b"\n"))
                    else:
                        zf.write(p, arc)
                    count += 1
    print(f"[SYNC] Packed {count} files -> {bundle} ({bundle.stat().st_size / 1024:.1f} KB)")

    env = build_colab_env()
    run_retry(["colab", "upload", "-s", args.session, str(bundle), "/content/code_bundle.zip"], env)

    extract_script = root / "scripts" / "_extract_bundle_remote.py"
    extract_script.write_text(
        "import pathlib, zipfile\n"
        "work = pathlib.Path('/content/work_f4')\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile('/content/code_bundle.zip', 'r') as zf:\n"
        "    zf.extractall(work)\n"
        "print('[SYNC-REMOTE] Extracted into', work)\n",
        encoding="utf-8",
    )
    run_retry(["colab", "exec", "-s", args.session, "-f", str(extract_script)], env)


if __name__ == "__main__":
    main()
