"""抗断线远端后台任务管理器：把耗时训练用 nohup/setsid 独立运行在 Colab VM 上，彻底免疫本地代理 WebSocket 抖动。

用法:
  python scripts/remote_bg.py launch lgb  "python3 -u -m src.train_lgb --config configs/default.yaml && python3 -u -m src.sync_checkpoint --config configs/default.yaml --push"
  python scripts/remote_bg.py check  lgb
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import tempfile
import time


from push_code import build_colab_env


def _colab_exec_retry(session: str, code: str, retries: int = 4) -> str:
    env = build_colab_env()

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = tf.name

    try:
        for attempt in range(1, retries + 1):
            try:
                proc = subprocess.run(
                    ["colab", "exec", "-s", session, "--timeout", "40", "-f", tmp_path],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=55,
                )
                if proc.returncode == 0:
                    return proc.stdout
                last_err = f"rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}"
                print(f"[BG WARN] attempt {attempt}/{retries} rc={proc.returncode}", flush=True)
            except subprocess.TimeoutExpired:
                last_err = "local subprocess timeout (55s)"
                print(f"[BG WARN] attempt {attempt}/{retries} timed out (55s), retrying...", flush=True)
            if attempt < retries:
                time.sleep(2 * attempt)
        raise SystemExit(f"colab exec failed after {retries} retries:\n{last_err}")
    finally:
        pathlib.Path(tmp_path).unlink(missing_ok=True)


def cmd_launch(session: str, tag: str, shell_cmd: str) -> None:
    code = (
        "import os, pathlib, subprocess\n"
        f"tag = {tag!r}\n"
        f"shell_cmd = {shell_cmd!r}\n"
        "work = pathlib.Path('/content/work_f4')\n"
        "log_dir = work / 'artifacts' / 'bg_logs'\n"
        "log_dir.mkdir(parents=True, exist_ok=True)\n"
        "log_file = log_dir / f'{tag}.log'\n"
        "rc_file = log_dir / f'{tag}.rc'\n"
        "pid_file = log_dir / f'{tag}.pid'\n"
        "sh_file = log_dir / f'{tag}.sh'\n"
        "if rc_file.exists():\n"
        "    rc_file.unlink()\n"
        "script_body = (\n"
        "    '#!/usr/bin/env bash\\n'\n"
        "    'cd /content/work_f4\\n'\n"
        "    'export PYTHONPATH=/content/work_f4\\n'\n"
        "    'export PYTHONUNBUFFERED=1\\n'\n"
        "    f'( {shell_cmd} ) > {log_file} 2>&1\\n'\n"
        "    'RC=$?\\n'\n"
        "    f'echo $RC > {rc_file}\\n'\n"
        "    'exit $RC\\n'\n"
        ")\n"
        "sh_file.write_text(script_body, encoding='utf-8')\n"
        "os.chmod(sh_file, 0o755)\n"
        "p = subprocess.Popen(\n"
        "    ['bash', str(sh_file)],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        "    start_new_session=True,\n"
        ")\n"
        "pid_file.write_text(str(p.pid), encoding='utf-8')\n"
        "print(f'[BG LAUNCHED] tag={tag} pid={p.pid} log={log_file}')\n"
    )
    out = _colab_exec_retry(session, code)
    print(out.strip())


def cmd_check(session: str, tag: str, tail_lines: int = 35) -> None:
    code = f"""
import os, pathlib

work = pathlib.Path('/content/work_f4')
log_dir = work / 'artifacts' / 'bg_logs'
log_file = log_dir / '{tag}.log'
rc_file = log_dir / '{tag}.rc'
pid_file = log_dir / '{tag}.pid'

pid = int(pid_file.read_text().strip()) if pid_file.is_file() else -1
alive = False
if pid > 0:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

rc = rc_file.read_text().strip() if rc_file.is_file() else 'RUNNING'
print(f'[BG STATUS] tag={tag} pid={{pid}} alive={{alive}} rc={{rc}}')
if log_file.is_file():
    lines = log_file.read_text(encoding='utf-8', errors='replace').splitlines()
    print(f'--- TAIL {{min(len(lines), {tail_lines})}}/{{len(lines)}} ---')
    for ln in lines[-{tail_lines}:]:
        print(ln)
else:
    print('(no log yet)')
"""
    out = _colab_exec_retry(session, code)
    print(out.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="shein-f4")
    sub = ap.add_subparsers(dest="action", required=True)

    p_l = sub.add_parser("launch")
    p_l.add_argument("tag")
    p_l.add_argument("cmd")

    p_c = sub.add_parser("check")
    p_c.add_argument("tag")
    p_c.add_argument("--tail", type=int, default=35)

    args = ap.parse_args()
    if args.action == "launch":
        cmd_launch(args.session, args.tag, args.cmd)
    elif args.action == "check":
        cmd_check(args.session, args.tag, args.tail)


if __name__ == "__main__":
    main()
