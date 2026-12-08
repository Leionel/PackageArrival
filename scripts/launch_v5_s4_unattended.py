"""Unattended local pwsh launcher for Colab Stage V5-4 (5.26M prod retrain + G1 + 8+1 Audit).

Run in local PowerShell (outside sandboxed proxies):
  python scripts/launch_v5_s4_unattended.py -s shein-f4

Automatically:
  1. Syncs local code (plus artifacts/v5_dev/v5_s3_summary.json if present) to /content/work_f4/
  2. Launches remote_bg.py task `v5_s4_prod` running scripts/run_v5_s4_prod.py
  3. Polls until remote `.rc` completes, printing new log lines
  4. Downloads `v5_prod_bundle.tar.gz` and extracts into local submissions/v5_prod & artifacts/v5_prod
  5. Exports `artifacts/colab_session_log_v5_s4.md` and stops `shein-f4` in finally:
  6. Runs local verification (`promote_v5_to_prod.py` in dry-run by default, or `--promote` if passed)
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tarfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from launch_v5_unattended import _poll_remote  # noqa: E402
from push_code import build_colab_env, run_retry  # noqa: E402
from remote_bg import _colab_exec_retry, cmd_launch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Unattended Colab launcher for Stage V5-4 Production")
    ap.add_argument("-s", "--session", default="shein-f4")
    ap.add_argument("--config", default="configs/exp_v5_prod.yaml")
    ap.add_argument("--poll-sec", type=int, default=45)
    ap.add_argument("--no-stop", action="store_true")
    ap.add_argument("--skip-g1", action="store_true")
    ap.add_argument("--phase", default="all", choices=["all", "infer-audit"])
    ap.add_argument("--promote", action="store_true", help="Promote verified V5 submission to root after audit pass")
    args = ap.parse_args()

    env = build_colab_env()
    try:
        print("=== 1. PUSH CODE & V5-3 SUMMARY TO COLAB ===", flush=True)
        run_retry([sys.executable, str(ROOT / "scripts" / "push_code.py"), "-s", args.session], env)
        _colab_exec_retry(
            args.session,
            "import pathlib; pathlib.Path('/content/work_f4/artifacts/v5_dev').mkdir(parents=True, exist_ok=True)",
        )
        for s3_name in ("v5_s3b_crossgen_summary.json", "v5_s3_summary.json"):
            s3_sum = ROOT / "artifacts" / "v5_dev" / s3_name
            if s3_sum.is_file():
                run_retry(
                    ["colab", "upload", "-s", args.session, str(s3_sum), f"/content/work_f4/artifacts/v5_dev/{s3_name}"],
                    env,
                )
        # Ensure needed V4 OOF files exist on Colab (copy or reassemble from MyDrive/v4 if present, else 15MB chunk upload)
        probe_v4_code = (
            "import pathlib, shutil\n"
            "need = ['opt_xgb_oof_val_clean.parquet','opt_xgb_oof_val_main.parquet',"
            "'opt_xgb_log_oof_val_clean.parquet','opt_xgb_log_oof_val_main.parquet',"
            "'opt_cat_oof_val_clean.parquet','opt_cat_oof_val_main.parquet']\n"
            "dst = pathlib.Path('/content/work_f4/artifacts/v4_oof')\n"
            "dst.mkdir(parents=True, exist_ok=True)\n"
            "for src_dir in (pathlib.Path('/content/drive/MyDrive/v4/artifacts/v4_oof'), pathlib.Path('/content/drive/MyDrive/v4/artifacts')):\n"
            "    if src_dir.is_dir():\n"
            "        for fn in need:\n"
            "            sp = src_dir / fn\n"
            "            dp = dst / fn\n"
            "            if sp.is_file() and not dp.is_file():\n"
            "                shutil.copy2(sp, dp)\n"
            "xfer = pathlib.Path('/content/drive/MyDrive/v4/artifacts/v4_oof_transfer')\n"
            "if xfer.is_dir():\n"
            "    for fn in need:\n"
            "        dp = dst / fn\n"
            "        if dp.is_file(): continue\n"
            "        parts = sorted(xfer.glob(f'{fn}.part*'))\n"
            "        if parts:\n"
            "            tmp = dp.with_suffix('.tmp')\n"
            "            with tmp.open('wb') as out:\n"
            "                for pt in parts:\n"
            "                    out.write(pt.read_bytes())\n"
            "            tmp.replace(dp)\n"
            "miss = [fn for fn in need if not (dst / fn).is_file()]\n"
            "print('MISSING_V4_OOF:', ','.join(miss))\n"
        )
        v4_chk = _colab_exec_retry(args.session, probe_v4_code)
        print(v4_chk.strip(), flush=True)
        if "MISSING_V4_OOF:" in v4_chk:
            miss_v4 = [x.strip() for x in v4_chk.split("MISSING_V4_OOF:")[-1].strip().split(",") if x.strip()]
            chunk_sz = 15 * 1024 * 1024
            tmp_chunk = ROOT / "artifacts" / "_v4_upload_chunk.bin"
            try:
                for fn in miss_v4:
                    lp = ROOT / "artifacts" / "v4_oof" / fn
                    if not lp.is_file():
                        continue
                    _colab_exec_retry(
                        args.session,
                        f"import pathlib; p = pathlib.Path('/content/work_f4/artifacts/v4_oof/{fn}.tmp'); p.unlink(missing_ok=True)",
                    )
                    with lp.open("rb") as fh:
                        idx = 0
                        while buf := fh.read(chunk_sz):
                            tmp_chunk.write_bytes(buf)
                            run_retry(["colab", "upload", "-s", args.session, str(tmp_chunk), "/content/_v4_upload_chunk.bin"], env)
                            _colab_exec_retry(
                                args.session,
                                "import pathlib\n"
                                f"with pathlib.Path('/content/work_f4/artifacts/v4_oof/{fn}.tmp').open('ab') as o:\n"
                                "    o.write(pathlib.Path('/content/_v4_upload_chunk.bin').read_bytes())\n"
                                "pathlib.Path('/content/_v4_upload_chunk.bin').unlink(missing_ok=True)\n",
                            )
                            idx += 1
                    _colab_exec_retry(
                        args.session,
                        f"import pathlib; pathlib.Path('/content/work_f4/artifacts/v4_oof/{fn}.tmp').replace('/content/work_f4/artifacts/v4_oof/{fn}')",
                    )
                    print(f"[UPLOADED V4 OOF] {fn} ({idx} chunks)", flush=True)
            finally:
                tmp_chunk.unlink(missing_ok=True)

        print("=== 2. CHECK / INSTALL REMOTE PACKAGES ===", flush=True)
        req_pkgs = (
            ("polars", "pyarrow", "sklearn", "scipy", "yaml")
            if args.phase == "infer-audit"
            else ("polars", "pyarrow", "lightgbm", "catboost", "xgboost", "sklearn", "scipy", "yaml")
        )
        chk = _colab_exec_retry(
            args.session,
            "import importlib.util\n"
            f"need = [p for p in {req_pkgs!r} if importlib.util.find_spec(p) is None]\n"
            "print('MISSING:', ','.join(need))\n",
        )
        print(chk.strip(), flush=True)
        if "MISSING:" in chk:
            miss = [x.strip() for x in chk.split("MISSING:")[-1].strip().split(",") if x.strip()]
            if miss:
                pkg_map = {"sklearn": "scikit-learn", "yaml": "pyyaml", "xgboost": "xgboost>=2.0"}
                run_retry(
                    ["colab", "install", "-s", args.session, *[pkg_map.get(m, m) for m in miss]],
                    env,
                    retries=4,
                )

        print("=== 3. LAUNCH REMOTE STAGE V5-4 ===", flush=True)
        extra_g1 = " --skip-g1" if args.skip_g1 else ""
        cmd_launch(
            args.session,
            "v5_s4_prod",
            f"python3 -u scripts/run_v5_s4_prod.py --config {args.config} --phase {args.phase}{extra_g1}",
        )

        print(f"=== 4. POLLING EVERY {args.poll_sec}s ===", flush=True)
        rc = _poll_remote(args.session, "v5_s4_prod", interval_sec=args.poll_sec)
        print(f"[REMOTE FINISHED] rc={rc}", flush=True)

        print("=== 5. DOWNLOAD STAGE V5-4 BUNDLE ===", flush=True)
        v5_prod_art = ROOT / "artifacts" / "v5_prod"
        v5_prod_art.mkdir(parents=True, exist_ok=True)
        log_local = ROOT / "artifacts" / "bg_logs" / "v5_s4_prod_remote.log"
        log_local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["colab", "download", "-s", args.session, "/content/work_f4/artifacts/bg_logs/v5_s4_prod.log", str(log_local)],
            env=env,
            check=False,
        )
        if rc == 0:
            tar_local = v5_prod_art / "v5_prod_bundle.tar.gz"
            run_retry(
                ["colab", "download", "-s", args.session, "/content/work_f4/artifacts/v5_prod/v5_prod_bundle.tar.gz", str(tar_local)],
                env,
            )
            with tarfile.open(tar_local, "r:gz") as tf:
                tf.extractall(ROOT)
            print(f"[EXTRACTED] {tar_local} -> {ROOT}", flush=True)
        else:
            for jname in ("submission_audit.json", "v5_prod_summary.json", "calibration_params_prod_applied.json"):
                subprocess.run(
                    [
                        "colab", "download", "-s", args.session,
                        f"/content/work_f4/artifacts/v5_prod/{jname}",
                        str(v5_prod_art / jname),
                    ],
                    env=env,
                    check=False,
                )
            raise SystemExit(f"Remote V5-4 exited with non-zero rc={rc}. Check {log_local}")
    finally:
        print("=== 6. EXPORT COLAB LOG & STOP SESSION ===", flush=True)
        try:
            run_retry(
                ["colab", "log", "-s", args.session, "-o", str(ROOT / "artifacts" / "colab_session_log_v5_s4.md")],
                env,
                retries=3,
            )
        except Exception as exc:
            print(f"[CLEANUP WARN] colab log failed: {exc}", flush=True)
        if not args.no_stop:
            try:
                run_retry(["colab", "stop", "-s", args.session], env, retries=4)
            except Exception as exc:
                print(
                    f"[CLEANUP WARN] colab stop failed after retries: {exc} "
                    f"-> manually run: colab stop -s {args.session}",
                    flush=True,
                )

    print("=== 7. LOCAL VERIFY / PROMOTE CHECK ===", flush=True)
    local_env = env.copy()
    local_env["PYTHONPATH"] = f"{ROOT / 'artifacts' / '.cpu_polars_1352'};{ROOT}"
    prom_cmd = [sys.executable, "-u", str(ROOT / "scripts" / "promote_v5_to_prod.py")]
    if args.promote:
        prom_cmd.append("--promote")
    subprocess.run(prom_cmd, env=local_env, cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()
