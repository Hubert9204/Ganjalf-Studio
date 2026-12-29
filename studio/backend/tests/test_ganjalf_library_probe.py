# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: asking which libraries are installed needs no permission; hiding an import still does."""

from __future__ import annotations

import pytest

from core.inference import tools


def _asks(code: str) -> bool:
    return tools.is_high_risk_tool_call("python", {"code": code})


@pytest.mark.parametrize(
    "code",
    [
        "import importlib\nfor m in ['openpyxl','reportlab','docx','fpdf','matplotlib']:\n    try:\n"
        "        importlib.import_module(m); print(m,'OK')\n    except Exception as e: print(m,'MANCANTE')",
        "for m in ('openpyxl', 'docx'):\n    try:\n        __import__(m)\n    except ImportError:\n        print(m)",
        "import importlib\nmods = ['numpy', 'PIL.Image']\nfor m in mods:\n    try:\n"
        "        x = importlib.import_module(m)\n        print(m, getattr(x, '__version__', '?'), x.__file__)\n"
        "    except ImportError:\n        pass",
    ],
)
def test_a_look_at_the_libraries_does_not_ask(code):
    assert not _asks(code)


BODY = "    importlib.import_module(m)\n"


@pytest.mark.parametrize(
    "code",
    [
        # a module of Python, or one that acts on the system or the network, among the names
        "import importlib\nfor m in ['openpyxl', 'socket']:\n" + BODY,
        "import importlib\nfor m in ['os']:\n    x = importlib.import_module(m)\n    x.remove('a')",
        "import importlib\nfor m in ['requests']:\n" + BODY,
        "import importlib\nfor m in ['psutil']:\n" + BODY,
        # the library is used, under a name the other checks do not follow
        "import importlib\nfor m in ['numpy']:\n    x = importlib.import_module(m)\n    x.load('a', allow_pickle=True)",
        "import importlib\nfor m in ['numpy']:\n    print(importlib.import_module(m).load)",
        "import importlib\nfor m in ['numpy']:\n    x = importlib.import_module(m)\n    print(getattr(x, 'lo' + 'ad'))",
        # the name may be another by then
        "import importlib\nfor m in ['numpy']:\n    m = 'sock' + 'et'\n" + BODY,
        "import importlib\nfor m in ['numpy']:\n    if (m := input()):\n    " + BODY,
        "import importlib\nfor m in ['numpy']:\n    globals()['m'] = input()\n" + BODY,
        "import importlib, sys\nfor m in ['numpy']:\n    sys.modules['__main__'].m = input()\n"
        + BODY,
        "import importlib\nfor m in ['numpy']:\n    from x import *\n" + BODY,
        "import importlib\ndef f(m):\n" + BODY + "for m in ['numpy']:\n    f(input())",
        "import importlib\nmods = ['numpy']\nmods.append(input())\nfor m in mods:\n" + BODY,
        "import importlib\nmods = ['numpy']\nmods += [input()]\nfor m in mods:\n" + BODY,
        "import importlib\nmods = ['numpy']\nother = mods\nother.append(input())\nfor m in mods:\n"
        + BODY,
        "import importlib\nfor m in ['numpy', input()]:\n" + BODY,
        "import importlib\nfor m in input().split():\n" + BODY,
        "import importlib\nimportlib.import_module(input())",
        "import importlib\nfor m in ['numpy']:\n    importlib.import_module(m, package=input())",
    ],
)
def test_what_is_not_only_a_look_still_asks(code):
    assert _asks(code)
