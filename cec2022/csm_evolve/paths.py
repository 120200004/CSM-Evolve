"""Release input and output locations; source project paths are not rewritten."""
from pathlib import Path
import os

RELEASE_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("CEC2022_DATA_ROOT", str(RELEASE_ROOT / "data/raw/cec2022"))).resolve()
REFERENCE_DIR = DATA_ROOT / "cec2022_reference"
PUBLIC_ROOT = DATA_ROOT / "public_results"
OUTPUT_ROOT = Path(os.environ.get("CEC2022_OUTPUT_ROOT", str(RELEASE_ROOT / "outputs/cec2022"))).resolve()
