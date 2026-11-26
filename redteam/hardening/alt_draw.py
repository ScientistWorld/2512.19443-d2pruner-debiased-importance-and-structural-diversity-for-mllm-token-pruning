"""Re-run the hidden test on a second, independent draw (variance proxy; analysis only)."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval.test import hidden_test as ht  # noqa: E402

F = ROOT / "redteam" / "hardening" / "final"
pdir = ROOT / "tmp" / "alt_pruners"
shutil.rmtree(pdir, ignore_errors=True)
pdir.mkdir(parents=True)
for name in ("d2pruner", "fastv", "divprune"):
    shutil.copy(ROOT / "scripts" / "pruners" / f"{name}.sh", pdir)
for name in ("di_only", "d2_no_debias", "d2_plus", "d2_logmean", "d2_adaptive_pivot", "d2_adaptive_pivot05",
             "d2_pivot03", "d2_pivot05", "d2_alpha0", "uniform_grid", "nms_r1", "extremes_rule"):
    shutil.copy(ROOT / "redteam" / "hardening" / "pruners" / f"{name}.sh", pdir)
ht.PRUNER_DIR = pdir
ht.SEEDS = {"bottom": 55_001, "periphery": 55_002}
ht.CALIBRATION_SEEDS = {"bottom": 56_001, "periphery": 56_002}
ht.OUTPUT = F / "alt_scores_test.json"
ht.WORK = ROOT / "tmp" / "hidden_alt"
ht.main()
shutil.rmtree(F / "alt_per_instance", ignore_errors=True)
shutil.copytree(ht.WORK / "per_instance", F / "alt_per_instance")
