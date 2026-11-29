"""Structure study: how the interaction structure of a task (order and placement) decides the entangler
topology a VQC needs, and whether a classical detector can design that topology from data.

Entry point: python -m src.structure.cli <subcommand>. Configs: configs/structure_*.yaml. This subpackage
only imports the main study's modules; it never writes a main-study file. The main study's code hash
(src.common.code_hash) covers src/*.py only, so these files leave the main run's selfcheck untouched.
"""
