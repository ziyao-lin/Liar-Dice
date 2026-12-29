"""Train both existing PPO paths for one small CPU rollout; no performance claim."""
import argparse
from pathlib import Path

from rl_specialized.training.train_specialized import TrainConfig, SpecializedTrainer
from rl_specialized.training.train_selfplay import SelfPlayConfig, SelfPlayTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/portfolio-ppo-smoke"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    specs = [
        ("ppo", SpecializedTrainer, TrainConfig(
            total_timesteps=32, n_steps=32, batch_size=16, policy_hidden_size=32,
            device="cpu", tensorboard_log=str(args.out / "ppo-log"))),
        ("selfplay", SelfPlayTrainer, SelfPlayConfig(
            total_timesteps=32, n_steps=32, n_epochs=1, batch_size=16,
            policy_hidden_size=32, device="cpu",
            tensorboard_log=str(args.out / "selfplay-log"), snapshot_freq=16)),
    ]
    for name, trainer_cls, config in specs:
        trainer = trainer_cls(config)
        try:
            trainer.train()
            trainer.model.save(str(args.out / name))
            print(f"{name}: timesteps={trainer.model.num_timesteps}, updates={trainer.model._n_updates}")
            assert trainer.model.num_timesteps == 32 and trainer.model._n_updates > 0
        finally:
            trainer.train_env.close()
            trainer.eval_env.close()


if __name__ == "__main__":
    main()
