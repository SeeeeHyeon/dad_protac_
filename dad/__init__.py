import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / ".deps"))

# LinkerNet can be a sibling checkout or live in the parent workspace.
LINKERNET = Path(os.environ.get("LINKERNET_ROOT", ROOT.parent / "LinkerNet")).expanduser()
if "LINKERNET_ROOT" not in os.environ and not LINKERNET.is_dir():
    LINKERNET = ROOT.parents[1] / "LinkerNet"
LINKERNET = LINKERNET.resolve()
