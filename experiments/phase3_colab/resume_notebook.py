"""Durable Drive entry point: restore scripts and dispatch visible setup."""
from pathlib import Path
import runpy,zipfile

source=Path('/content/drive/MyDrive/tennis_cv_experiments_v3/recovery/phase3_bootstrap.zip')
assert source.is_file(),'Mount Drive before running this entry point'
root=Path('/content')
with zipfile.ZipFile(source) as archive:
    assert archive.testzip() is None
    for name in archive.namelist():
        assert (root/name).resolve().is_relative_to(root),'Unsafe archive path'
        # An existing active workspace keeps its queue and completion records.
        target=root/name
        if name.startswith('phase2_control/') and target.exists():continue
        if name.startswith('phase2_runs/') and target.exists():continue
        archive.extract(name,root)
runpy.run_path('/content/phase2_tools/visible_setup.py',run_name='__main__')
