"""Unattended local pwsh launcher for Colab L4 Stage V5-1 + Stage V5-2.

Run in local PowerShell (outside sandboxed proxies):
  python scripts/launch_v5_unattended.py -s shein-f4

Automatically:
  1. Syncs local code to /content/work_f4/ via push_code.py
  2. Launches remote_bg.py task `v5_s1_s2` (immune to WebSocket drops)
  3. Polls until remote `.rc` arrives, printing new log lines
  4. Downloads `v5_oof_bundle.tar.gz` + summaries and extracts into local artifacts/
  5. Exports `artifacts/colab_session_log_v5_s1_s2.md` and stops `shein-f4` in finally:
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tarfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from push_code import build_colab_env, run_retry  # noqa: E402
from remote_bg import _colab_exec_retry, cmd_launch  # noqa: E402


def _poll_remote(session: str, tag: str, interval_sec: int = 45) -> int:
    seen_lines = 0
    while True:
        code = f"""
import pathlib
p = pathlib.Path('/content/work_f4/artifacts/bg_logs/{tag}.log')
rc = pathlib.Path('/content/work_f4/artifacts/bg_logs/{tag}.rc')
lines = p.read_text(encoding='utf-8', errors='replace').splitlines() if p.is_file() else []
print('__LEN__', len(lines))
for ln in lines[{seen_lines}:]:
    print(ln)
if rc.is_file():
    print('__RC__', rc.read_text().strip())
"""
        try:
            out = _colab_exec_retry(session, code, retries=4)
            rc_val = None
            for ln in out.splitlines():
                if ln.startswith("__LEN__ "):
                    seen_lines = int(ln.split()[1])
                elif ln.startswith("__RC__ "):
                    rc_val = int(ln.split()[1])
                else:
                    print(ln, flush=True)
            if rc_val is not None:
                return rc_val
        except BaseException as exc:
            print(f"[POLL WARN] transient check error: {exc}", flush=True)
        time.sleep(interval_sec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="shein-f4")
    ap.add_argument("--poll-sec", type=int, default=45)
    ap.add_argument("--no-stop", action="store_true", help="Keep Colab session running on exit")
    ap.add_argument("--skip-s3", action="store_true", help="Skip local CPU Stage V5-3 after download")
    args = ap.parse_args()

    env = build_colab_env()
    try:
        print("=== 1. PUSH CODE TO COLAB ===", flush=True)
        run_retry([sys.executable, str(ROOT / "scripts" / "push_code.py"), "-s", args.session], env)

        print("=== 2. CHECK / INSTALL REMOTE PACKAGES ===", flush=True)
        chk = _colab_exec_retry(
            args.session,
            "import importlib.util\n"
            "need = [p for p in ('polars','pyarrow','lightgbm','catboost','xgboost','sklearn','scipy','yaml') "
            "if importlib.util.find_spec(p) is None]\n"
            "print('MISSING:', ','.join(need))\n",
        )
        print(chk.strip(), flush=True)
        if "MISSING:" in chk:
            miss = [x.strip() for x in chk.split("MISSING:")[-1].strip().split(",") if x.strip()]
            if miss:
                pkg_map = {"sklearn": "scikit-learn", "yaml": "pyyaml", "xgboost": "xgboost>=2.0"}
                pkgs = [pkg_map.get(m, m) for m in miss]
                subprocess.run(["colab", "install", "-s", args.session, *pkgs], env=env, check=True)

        print("=== 3. LAUNCH REMOTE STAGE V5-1 + V5-2 ===", flush=True)
        cmd_launch(
            args.session,
            "v5_s1_s2",
            "python3 -u scripts/run_v5_s1_s2_colab.py --config configs/exp_v5_train.yaml",
        )

        print(f"=== 4. POLLING EVERY {args.poll_sec}s ===", flush=True)
        rc = _poll_remote(args.session, "v5_s1_s2", interval_sec=args.poll_sec)
        print(f"[REMOTE FINISHED] rc={rc}", flush=True)

        print("=== 5. DOWNLOAD ARTIFACTS TO LOCAL WORKSPACE ===", flush=True)
        art = ROOT / "artifacts"
        v5_dev = art / "v5_dev"
        v5_dev.mkdir(parents=True, exist_ok=True)
        for remote, local in [
            ("/content/work_f4/artifacts/v5_dev/v5_s1_summary.json", v5_dev / "v5_s1_summary.json"),
            ("/content/work_f4/artifacts/v5_dev/v5_s2_summary.json", v5_dev / "v5_s2_summary.json"),
            ("/content/work_f4/artifacts/bg_logs/v5_s1_s2.log", art / "bg_logs" / "v5_s1_s2_remote.log"),
        ]:
            local.parent.mkdir(parents=True, exist_ok=True)
            for _dl_try in range(2):
                proc_dl = subprocess.run(["colab", "download", "-s", args.session, remote, str(local)], env=env, check=False)
                if proc_dl.returncode == 0:
                    break
                time.sleep(2)

        if rc == 0:
            tar_local = art / "v5_oof_bundle.tar.gz"
            run_retry(
                ["colab", "download", "-s", args.session, "/content/work_f4/artifacts/v5_oof_bundle.tar.gz", str(tar_local)],
                env,
            )
            with tarfile.open(tar_local, "r:gz") as tf:
                tf.extractall(art)
            print(f"[EXTRACTED] {tar_local} -> {art / 'v5_oof'}", flush=True)
        else:
            raise SystemExit(f"Remote V5-1/V5-2 exited with non-zero rc={rc}. Check artifacts/bg_logs/v5_s1_s2_remote.log")
    finally:
        print("=== 6. EXPORT COLAB LOG & STOP SESSION ===", flush=True)
        subprocess.run(
            ["colab", "log", "-s", args.session, "-o", str(ROOT / "artifacts" / "colab_session_log_v5_s1_s2.md")],
            env=env,
            check=False,
        )
        if not args.no_stop:
            subprocess.run(["colab", "stop", "-s", args.session], env=env, check=False)

    if not args.skip_s3:
        print("=== 7. RUN STAGE V5-3 ON LOCAL CPU (0 CU) ===", flush=True)
        local_env = env.copy()
        local_env["PYTHONPATH"] = f"{ROOT / 'artifacts' / '.cpu_polars_1352'};{ROOT}"
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "scripts" / "run_v5_s3_oof_ablation.py")],
            env=local_env,
            cwd=str(ROOT),
            check=True,
        )


if __name__ == "__main__":
    main()
