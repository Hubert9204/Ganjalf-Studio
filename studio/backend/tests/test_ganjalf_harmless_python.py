# SPDX-License-Identifier: AGPL-3.0-only
"""``print('medio 4,1 (su 255)')`` was refused as the command ``su``. What can run something still is."""

import shlex

import pytest

from core.inference.harmless_python import only_computes
from core.inference.tools import _find_blocked_commands, is_high_risk_tool_call


def _blocked(command: str) -> set[str]:
    return _find_blocked_commands(command, posix = True)


def _python(source: str) -> str:
    return f"python3 -c {shlex.quote(source)}"


HARMLESS = [
    "for t in [2, 7]:\n    print(f't={t}: medio {t * 1.5:.1f}  (su 255)')",
    "print('punteggio 8 (su 10); su richiesta anche altro')",
    "import math\nprint(round(math.sqrt(2), 3), '(su 3 cifre)')",
    "import csv\nrighe = list(csv.DictReader(open('voti.csv')))\nprint(len(righe), '(su 30)')",
    "import re, statistics as st\nv = [int(x) for x in re.findall(r'\\d+', '1 2 3')]\nprint(st.mean(v), '(su 3)')",
    "from collections import Counter\nprint(Counter('banana').most_common(1), '(su 6)')",
    "def f(x):\n    return x ** 2\nprint(sorted(map(f, range(3)), key=lambda v: -v), '(su 3)')",
]


@pytest.mark.parametrize("source", HARMLESS)
def test_words_that_are_only_printed_are_no_command(source):
    assert _blocked(_python(source)) == set()
    assert _blocked(f"cd conti && {_python(source)}") == set()


def test_the_double_quotes_the_model_writes():
    assert _blocked("python3 -c \"print('(su 255)')\"") == set()
    assert _blocked('python3 -c "print(\\"(su 255)\\")"') == set()


@pytest.mark.parametrize(
    "source",
    [
        # A shell started from Python, by every road to one.
        "import os; os.system('(su root)')",
        "import subprocess; subprocess.run('(su root)', shell=True)",
        "__import__('os').system('(su root)')",
        "exec('import os; os.system(\"(su root)\")')",
        'eval(\'__import__("os").system("(su root)")\')',
        "from os import system; system('(su root)')",
        "import re; re.enum.sys.modules['os'].system('(su root)')",
        "import re as r; x = r; x.enum.sys.modules['os'].system('(su root)')",
        "from re import enum; enum.sys.modules['os'].system('(su root)')",
        "print.__self__.__import__('os').system('(su root)')",
        "().__class__.__base__.__subclasses__()[0]('(su root)')",
        "(x for x in []).gi_frame.f_builtins['eval']('(su root)')",
        "import operator, random; operator.attrgetter('__globals__')(random)('(su root)')",
        "import string; string.Formatter().get_field('0.__init__', [1], {}); print('(su root)')",
        "try:\n    1 / 0\nexcept Exception as e:\n    e.with_traceback(None).tb_frame.f_globals['x']('(su root)')",
        "match print:\n    case object(__self__=b):\n        b.__import__('os').system('(su root)')",
        "getattr(__builtins__, 'eval')('(su root)')",
        "globals()['__builtins__'].eval('(su root)')",
        "breakpoint(); print('(su root)')",
        # A file somebody runs later.
        "open('x.sh', 'w').write('(su root)')",
        "open('x.sh', mode='a').write('(su root)')",
        "m = 'w'; open('x.sh', m).write('(su root)')",
        "o = open; o('x.sh', 'w').write('(su root)')",
        "open(*['x.sh', 'w']).write('(su root)')",
        "open('x', opener=print).read(); print('(su root)')",
        "import json; json = 1; print('(su root)')",
        "print = eval; print('(su root)')",
        "this is no python (su root)",
    ],
)
def test_a_program_that_could_run_it_is_still_refused(source):
    assert not only_computes(source)
    assert _blocked(_python(source)) == {"su"}


@pytest.mark.parametrize(
    "command",
    [
        # What is printed goes somewhere else than to the user.
        "{} | bash",
        "{} > x.sh; bash x.sh",
        "{} >> ~/.profile",
        "bash <({})",
        "$({})",
        "eval `{}`",
        "eval $({})",
        # The word is beside the program, not in it.
        "{}; su",
        "{} && (su root)",
        "(su root); {}",
        "echo 'x; su root'; {}",
        # Another python3.
        "PATH=. {}",
        "alias python3=bash; {}",
        "python3() {{ eval 1; }}; {}",
    ],
)
def test_the_rest_of_the_command_is_searched_as_before(command):
    assert "su" in _blocked(command.format("python3 -c \"print('(su 255)')\""))


@pytest.mark.parametrize(
    "command",
    [
        'echo "(su root)"',
        'bash -c "(su root)"',
        "sh -c \"python3 -c 'print(1)'; su\"",
        "perl -e 'system(\"(su root)\")'",
        "python3 -i -c \"print('(su 255)')\"",
        "python3 -c \"print('$(su root)')\"",
        "python3 -c \"print('`su root`')\"",
        "echo \"python3 -c 'print(1)' (su root)\"",
        "xargs python3 -c 'import os; os.system(\"(su root)\")'",
        "su -c \"python3 -c 'print(1)'\"",
        "python3 -c 'print(1)'\"(su root)\"",
    ],
)
def test_other_commands_are_refused_as_before(command):
    assert "su" in _blocked(command)


@pytest.mark.parametrize(
    "source",
    [
        "ang = i * math.pi / 2 + math.pi / 4",
        "x = a / b + c / d",
        "x = 1 + a / b / 2",
        "x = (w - t) / 2 + r / 3 + s / 4",
    ],
)
def test_a_sum_of_quotients_is_no_credential_path(source):
    """A flyer drawn with a rose asked for permission twice: its angles folded to three unknown pieces."""
    drawing = f"import math\nfrom pathlib import Path\nout = Path('fiori') / 'v.pdf'\n{source}\nprint(out)"
    assert not is_high_risk_tool_call("python", {"code": drawing})


@pytest.mark.parametrize(
    "source",
    [
        "print(open(a + '/' + b + '/' + c).read())",
        "print(open(f'{a}/{b}/{c}').read())",
        "print((Path(a) / b / c).read_text())",
        "print(open(str(Path(a) / b / c) + d).read())",
        "print(open(a + ('/' + b + '/') + c).read())",
        "print(open('/etc' + '/sha' + 'dow').read())",
        "n = 1 + 2 / x\nprint(open(a + '/' + b + '/' + c).read())",
    ],
)
def test_a_path_put_together_from_unknown_pieces_still_asks(source):
    code = f"import sys\nfrom pathlib import Path\na, b, c, d, x = sys.argv[1:]\n{source}"
    assert is_high_risk_tool_call("python", {"code": code})
