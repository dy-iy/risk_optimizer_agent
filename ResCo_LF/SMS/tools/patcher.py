"""兼容垫片：将 _read_lfs 委托给 ResCo_LF.core.ast_ops.read_lfs_ast。"""

from pathlib import Path
import sys

RESCO_ROOT = Path(__file__).resolve().parents[2]
if str(RESCO_ROOT) not in sys.path:
    sys.path.insert(0, str(RESCO_ROOT))

from core.ast_ops import read_lfs_ast as _read_lfs

__all__ = ["_read_lfs"]
