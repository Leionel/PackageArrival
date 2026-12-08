import os
import pathlib
import shutil
import zipfile

work_dir = pathlib.Path("/content/work_f4")
work_dir.mkdir(parents=True, exist_ok=True)
for stale in list(work_dir.iterdir()):
    if stale.is_file() and "\\" in stale.name:
        stale.unlink()

bundle = pathlib.Path("/content/code_bundle.zip")
if bundle.is_file():
    with zipfile.ZipFile(bundle, "r") as zf:
        zf.extractall(work_dir)
    print(f"[PROBE] Extracted {bundle} -> {work_dir}")
    print("[PROBE] Files in work_dir:", sorted(p.name for p in work_dir.iterdir()))

print("[PROBE] CPU cores:", os.cpu_count())
mem = open("/proc/meminfo").read().splitlines()[:3]
print("[PROBE] Memory:", " | ".join(mem))
du = shutil.disk_usage("/content")
print(f"[PROBE] Disk /content: total={du.total/1e9:.1f}GB, used={du.used/1e9:.1f}GB, free={du.free/1e9:.1f}GB")
print("[PROBE] Drive mounted:", pathlib.Path("/content/drive/MyDrive").exists())

for pkg in ["polars", "pyarrow", "lightgbm", "catboost", "xgboost", "torch", "sklearn", "scipy", "yaml", "matplotlib"]:
    try:
        m = __import__(pkg)
        print(f"[PROBE] {pkg}: {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        print(f"[PROBE] {pkg}: MISSING ({e})")
