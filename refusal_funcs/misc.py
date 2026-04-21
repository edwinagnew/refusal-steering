"""
Miscellaneous utilities: module reloader and Colab setup helpers.
"""

from __future__ import annotations

import importlib
import sys


# ── Module reloader ───────────────────────────────────────────────────────────
# %autoreload is broken on Colab with Python 3.12 + old IPython (imp removed).
# Call reload_all() after editing any .py file instead.

_MODULES = ["basics", "internals", "plotting", "misc"]


def reload(name: str) -> None:
    if name in sys.modules:
        importlib.reload(sys.modules[name])
        print("reloaded", name)


def reload_all() -> None:
    """Reload all project modules in dependency order."""
    for name in _MODULES:
        reload(name)
