# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class G1SonicRslRlPpoCfg(RslRlOnPolicyRunnerCfg):
    """Base PPO config for G1 SONIC environments."""

    num_steps_per_env = 24
    max_iterations = 100_000
    save_interval = 500
    experiment_name = "g1_sonic"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[1024, 512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[1024, 512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=0.1,
    )


@configclass
class G1SonicReconHandRslRlPpoCfg(G1SonicRslRlPpoCfg):
    """PPO config for ReconHand (planner reference). From exp201."""

    experiment_name = "g1_sonic_recon_hand"
    max_iterations = 5_000

    actor = RslRlMLPModelCfg(
        hidden_dims=[1024, 512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[1024, 512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=0.1,
    )


@configclass
class G1SonicReconHandStage1RslRlPpoCfg(G1SonicReconHandRslRlPpoCfg):
    """Stage 1 (no-collision warm-up)."""

    max_iterations = 5_000


@configclass
class G1SonicReconHandStage2RslRlPpoCfg(G1SonicReconHandRslRlPpoCfg):
    """Stage 2 (contact grounding) — resumes from a stage-1 checkpoint."""

    max_iterations = 50_000


@configclass
class G1SonicReconHandStage3RslRlPpoCfg(G1SonicReconHandRslRlPpoCfg):
    """Stage 3 (full-sequence finetune) — additional iters on resume."""

    max_iterations = 5_000
