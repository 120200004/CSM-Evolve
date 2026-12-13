from pathlib import Path
import os
import sys
ROOT = Path(__file__).resolve().parent
for key in ("TMP", "TEMP", "TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "PIP_CACHE_DIR"):
    os.environ[key] = str(ROOT.parent / "outputs/bbob_cognitive_state_ablation/cache")
(ROOT.parent / "outputs/bbob_cognitive_state_ablation/cache").mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".deps")]
if __name__ == "__main__":
    from bbob_csm_agent.cli import main
    main()
