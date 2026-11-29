# Commands executed on LabRS

From project/geodata-3d-conditional in the verified repository, the Python
interpreter was ../../.venv/bin/python (PyTorch 2.8.0+cu128).

    ../../.venv/bin/python -u scripts/stage28_selective_pseudo_wells/run.py prepare --out experiments/stage28_selective_pseudo_wells/run_20261111_v1
    ../../.venv/bin/python -u scripts/stage28_selective_pseudo_wells/run.py flow --out experiments/stage28_selective_pseudo_wells/run_20261111_v1
    ../../.venv/bin/python -u scripts/stage28_selective_pseudo_wells/evaluate.py --out experiments/stage28_selective_pseudo_wells/run_20261111_v1
