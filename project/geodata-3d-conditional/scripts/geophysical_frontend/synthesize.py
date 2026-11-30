"""Recover a missing frozen observation in a separate truth-reading process."""
import argparse

from scripts.geophysical_frontend.assets import (REPO, STAGE25, config_and_receipts,
    read_json, run_directory, store_tensor, tensor_hash, verify_tensor, write_json)
from scripts.geophysical_frontend.numerics import rock_properties
from guidance.seismic import (acoustic_tables_from_config, build_seismic_observation,
                              seismic_operator_from_config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    out = run_directory(args.run_id)
    freeze, _, configs = config_and_receipts()
    if (REPO / freeze["observation"]["path"]).exists() or (out / "OBSERVATION_RECOVERY.json").exists():
        parser.error("Recovery is only for a missing frozen binary and runs once")
    if (out / "INPUTS.json").exists():
        parser.error("Recovery must precede input sealing")
    truth_record = read_json(STAGE25 / "evaluation_registry.json")["truth"]
    rock = verify_tensor(freeze["subsurface"])
    truth = verify_tensor(truth_record)
    tables, _ = acoustic_tables_from_config(configs["acoustic_codebook.json"], 15)
    cfg = configs["observation_config.json"]
    operator, _ = seismic_operator_from_config(cfg)
    props = rock_properties(truth, tables)
    import torch
    observation = build_seismic_observation(
        torch.cat((props["impedance"], props["slowness"]), dim=1).double(),
        rock, operator, uncertainty_amplitude=cfg["uncertainty_amplitude"],
        noise_seed=cfg["noise"]["seed"],
    )
    record = store_tensor(out / "arrays/recovered_observed.pt", observation.values)
    write_json(out / "OBSERVATION_RECOVERY.json", dict(
        observation=record, frozen=freeze["observation"], truth_source=truth_record,
        matches_frozen_tensor=tensor_hash(observation.values) == freeze["observation"]["tensor_sha256"],
    ))


if __name__ == "__main__":
    main()
