#!/bin/bash
# Job 1 of the hardening iteration: generator difficulty sweep + plumbing check
# of the new pruner-registry evaluators.
set -uo pipefail
cd /home/user
OUT=redteam/hardening/job1
mkdir -p "$OUT"

echo "== sweep =="; date
python redteam/hardening/sweep.py 250 > "$OUT/sweep.txt" 2>&1; echo "sweep rc=$?"
cat "$OUT/sweep.txt"

# plumbing: two deliberately broken pruners must score 0 everywhere
cat > scripts/pruners/zz_bad_budget.sh <<'EOS'
#!/bin/bash
set -euo pipefail
cd /home/user
python - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
inp, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for s in json.loads((inp / "settings.json").read_text())["settings"]:
    t = np.load(inp / f"{s}.npz")
    with (out / f"{s}.jsonl").open("w") as f:
        for i in range(t["attention"].shape[0]):
            for b in t["budgets"]:
                sel = np.argsort(-t["attention"][i])[: int(b) - 1].tolist()
                f.write(json.dumps({"sample_id": i, "budget": int(b), "selected_indices": sel}) + "\n")
PY
EOS
printf '#!/bin/bash\nexit 3\n' > scripts/pruners/zz_crash.sh

echo "== train eval =="; date
time bash scripts/evaluate_train.sh > "$OUT/train.log" 2>&1; echo "train rc=$?"
tail -n 80 "$OUT/train.log"
echo "== test eval =="; date
time bash scripts/evaluate_test.sh > "$OUT/test.log" 2>&1; echo "test rc=$?"
tail -n 120 "$OUT/test.log"
cp scoring/scores_test.json "$OUT/scores_test_job1.json" 2>/dev/null || true
cp scoring/scores_train.json "$OUT/scores_train_job1.json" 2>/dev/null || true
rm -f scripts/pruners/zz_bad_budget.sh scripts/pruners/zz_crash.sh
du -sh tmp/hidden_test tmp/train_eval 2>/dev/null
date
