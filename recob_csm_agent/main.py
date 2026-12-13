from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / "outputs" / "recob_csm_agent" / ".cache"
TEMP = CACHE / "tmp"
PATHS = {
    "TMP": TEMP,
    "TEMP": TEMP,
    "TMPDIR": TEMP,
    "HOME": CACHE / "home",
    "USERPROFILE": CACHE / "home",
    "APPDATA": CACHE / "appdata",
    "LOCALAPPDATA": CACHE / "localappdata",
    "XDG_CACHE_HOME": CACHE / "xdg",
    "MPLCONFIGDIR": CACHE / "mpl",
    "TORCH_HOME": CACHE / "torch",
    "NUMBA_CACHE_DIR": CACHE / "numba",
}
for name, path in PATHS.items():
    os.environ[name] = str(path)
os.environ["AG_AUTOMM_CACHE_DIR"] = str(CACHE / "autogluon")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
TEMP.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TEMP)
sys.dont_write_bytecode = True

sys.path.insert(0, str(ROOT / "src"))

from recob_csm_agent.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
