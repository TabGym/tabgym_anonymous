"""pandas.to_numeric survives hash-like strings once the TabFM guard is on."""

import subprocess
import sys

SCRIPT = """
import pandas as pd
from tabgym.benchmark.episode_baselines import guard_pandas_to_numeric
guard_pandas_to_numeric()
try:
    pd.to_numeric(pd.Series(["9e0489621039826745bb4bced46ce356", None], dtype=object))
except ValueError as error:
    print("raised", error)
print(pd.to_numeric(pd.Series(["9e0489621039826745bb", "1.5"], dtype=object), errors="coerce").tolist())
print(pd.to_numeric(pd.Series(["1e0004", "2"], dtype=object)).tolist())
print(pd.to_numeric(pd.Series(["3", "4.5"], dtype=object)).tolist())
"""


def test_guard_raises_or_coerces_instead_of_crashing():
    # A subprocess, since the unguarded failure is a segfault, not an exception.
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True)
    lines = out.stdout.splitlines()
    assert lines[0].startswith('raised Unable to parse string "9e0489621039826745bb4bced46ce356"')
    assert lines[1] == "[nan, 1.5]"
    assert lines[2] == "[10000.0, 2.0]"
    assert lines[3] == "[3.0, 4.5]"
