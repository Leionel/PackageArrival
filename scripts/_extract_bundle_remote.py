import pathlib, zipfile
work = pathlib.Path('/content/work_f4')
work.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile('/content/code_bundle.zip', 'r') as zf:
    zf.extractall(work)
print('[SYNC-REMOTE] Extracted into', work)
