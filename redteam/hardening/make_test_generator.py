"""Freeze a copy of the public generator into eval/test/generator.py.

The hidden test must not depend on agent-editable data/, so it keeps its own
copy of the generating process (same distribution, its own seeds).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "data" / "synthetic_grid.py").read_text()
head = '"""Frozen copy of the benchmark generator used by the hidden test.\n\nSame generating process as data/synthetic_grid.py at the time the gym was\nfrozen; the hidden test draws its own instances with its own seeds.\n"""\n'
body = src.split('"""', 2)[2]  # drop the module docstring
start = body.index("# Public train-side seeds.")
end = body.index("# ------", start)
body = body[:start] + body[end:]
body = body[: body.index("def main() -> None:")].rstrip() + "\n"
(ROOT / "eval" / "test" / "generator.py").write_text(head + body)
