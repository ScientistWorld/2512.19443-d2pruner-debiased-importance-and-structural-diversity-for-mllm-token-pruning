# Hardening analysis (iteration 11)

Analysis-only code and results behind `HARDENING.md`; nothing here is part of the gym.

- `sweep.py`: job 1 difficulty sweep (pre-palette generator).
- `choose_cfg.py`: job 2 automatic difficulty choice (writes `chosen_cfg.json`). Its choice is now folded into `data/synthetic_grid.py`; do not rerun it on the final generator.
- `make_test_generator.py`: freezes `data/synthetic_grid.py` into `eval/test/generator.py`.
- `variant_pruners.py`, `pruners/*.sh`: variants, ablations, hand rules and shortcut attempts behind the pruner interface. They are registered into `scripts/pruners/` only while a battery runs.
- `analyze.py`: raw rank vs the reference, with paired bootstrap intervals.
- `alt_draw.py`: the hidden test on a second, independent draw.
- `job1/`, `job2/final/`, `final/` (job 3): outputs. `final/battery.md` and `final/alt.md` hold the tables quoted in `HARDENING.md`.
