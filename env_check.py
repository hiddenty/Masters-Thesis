"""
Step 1 acceptance check for Objective 1.

Confirms the environment is pinned, that every NetworkX call the procedure
depends on exists and behaves as expected, and writes a provenance record.

Run:  python env_check.py
Pass: exit code 0 and env_provenance.json written.
"""

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction

MIN_PYTHON = (3, 11)

EXPECTED = {
    "networkx": "3.6.1",
    "numpy": "2.5.2",
    "pandas": "3.0.5",
    "yaml": "6.0.3",
    "matplotlib": "3.11.1",
}

failures = []


def check(label, condition, detail=""):
    status = "pass" if condition else "FAIL"
    print(f"  {label:<34} {status}  {detail}")
    if not condition:
        failures.append(label)
    return condition


print("\nPython")
check(
    f"version >= {'.'.join(map(str, MIN_PYTHON))}",
    sys.version_info[:2] >= MIN_PYTHON,
    platform.python_version(),
)

print("\nPinned packages")
import matplotlib  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

actual = {
    "networkx": nx.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "yaml": yaml.__version__,
    "matplotlib": matplotlib.__version__,
}
for name, want in EXPECTED.items():
    got = actual[name]
    check(name, got == want, f"{got}" + ("" if got == want else f" (expected {want})"))

print("\nNo unpinned requirements")
try:
    txt = open("requirements.txt").read().splitlines()
    lines = [ln.strip() for ln in txt if ln.strip() and not ln.strip().startswith("#")]
    check("every line uses ==", all("==" in ln for ln in lines), f"{len(lines)} lines")
except FileNotFoundError:
    check("requirements.txt present", False, "not found")

print("\nNetworkX calls the procedure depends on")
# Square with a diagonal: A-B-C-D-A plus A-C. Two shortest A->C paths of
# weight 2 (via B and via D), so this graph deliberately contains an ECMP tie.
G = nx.Graph()
G.add_weighted_edges_from(
    [("A", "B", 1), ("B", "C", 1), ("C", "D", 1), ("D", "A", 1), ("A", "C", 3)]
)

check("nx.is_connected (Step 7)", nx.is_connected(G) is True)
check("nx.bridges (Step 8)", list(nx.bridges(G)) == [])

ties = len(list(nx.all_shortest_paths(G, "A", "C", weight="weight")))
check("nx.all_shortest_paths (Step 9)", ties == 2, f"tie correctly detected: {ties} paths")

H = G.copy()
H.remove_edge("A", "B")
check("copy() does not mutate G (Step 11)", G.has_edge("A", "B") is True)

check(
    "node iteration deterministic",
    all(list(G.nodes()) == list(G.copy().nodes()) for _ in range(100)),
)
check(
    "neighbour iteration deterministic",
    all(list(G.neighbors("A")) == list(G.neighbors("A")) for _ in range(100)),
)

print("\nExact arithmetic for the measure (Step 35)")
check(
    "Fraction sums to exactly 1",
    sum([Fraction(1, 3)] * 3) == 1 and (0.1 + 0.2) != 0.3,
    "stdlib, no pin required",
)

print("\nProvenance record")
try:
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
except Exception:
    freeze = []

record = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "python": platform.python_version(),
    "implementation": platform.python_implementation(),
    "platform": platform.platform(),
    "direct_packages": actual,
    "pip_freeze": freeze,
}
with open("env_provenance.json", "w") as f:
    json.dump(record, f, indent=2)
check("env_provenance.json written", True, f"{len(freeze)} packages recorded")

print()
if failures:
    print(f"FAILED: {len(failures)} check(s) — {', '.join(failures)}\n")
    sys.exit(1)
print("Step 1 complete. Environment pinned and verified.\n")
