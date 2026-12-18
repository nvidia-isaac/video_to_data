# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Train a Vega residual policy or export a deterministic, unassisted replay."""

import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig


@hydra.main(
    version_base="1.3",
    config_path="../src/flash_chord/configs",
    config_name="train_virtuoso",
)
def main(cfg: DictConfig):
    import warp as wp

    from flash_chord.training.virtuoso.export import export
    from flash_chord.training.virtuoso.runner import train
    from flash_chord.training.virtuoso.vega import build_vega

    if cfg.export.checkpoint is not None:
        if not cfg.export.directory or not cfg.export.contract or cfg.scene.world_count != 1:
            raise ValueError("export needs scene.world_count=1, export.directory, and export.contract")
    elif cfg.export.directory or cfg.export.contract:
        raise ValueError("export also needs export.checkpoint")
    with wp.ScopedDevice(cfg.training.device):
        sim = build_vega(cfg)
        if cfg.export.checkpoint is not None:
            print(
                export(
                    sim,
                    cfg.export.checkpoint,
                    cfg.export.contract,
                    cfg.export.directory,
                )
            )
        else:
            out = Path(cfg.output_dir or HydraConfig.get().runtime.output_dir)
            print(train(sim, cfg.training, out, cfg.logging.log_interval))


if __name__ == "__main__":
    main()
