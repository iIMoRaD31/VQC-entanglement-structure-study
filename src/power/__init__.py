"""Power study: how weak an interaction the frozen structure detector finds (n_train, label noise,
interaction share), its false-positive rate on interaction-free tasks, and a classical check of whether
frequencies above one per feature raise accuracy (frequency headroom).

Classical only (no VQC). Entry point: python -m src.power.cli <subcommand>. Config: configs/power_sweep.yaml.
Lock: lock/power_lock.json. This subpackage only imports the main and structure studies' modules; it
never writes their files. src.common.code_hash covers src/*.py and the structure code hash covers
src/*.py and src/structure/*.py, so these files leave both studies' selfchecks untouched.
"""
