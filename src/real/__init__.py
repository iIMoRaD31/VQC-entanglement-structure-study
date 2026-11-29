"""Real-task study: the earlier real-task experiment's 9 binary tasks repeated with 8 PCA components on 8 qubits,
under the synthetic study's circuit, recipe and classical references, with the frozen structure detector.

Entry point: python -m src.real.cli <subcommand>. Config: configs/real_main.yaml. Lock: lock/real_lock.json.

The one deliberate exception to the folder's self-containment: the stored sentence embeddings of the
earlier experiment (about 228 MB, so they are not copied) are READ in place from the repository that
holds this folder (config external.repo_root, default ".."). Nothing outside this folder is ever written
or imported; the derived 8-feature angles of every (task, seed) are stored in data_real/features/ and
everything downstream (detector, classical models, circuits) reads only those files.
"""
