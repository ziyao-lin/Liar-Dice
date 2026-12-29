"""A trusted, unnormalized PPO policy with observable action probabilities."""
import numpy as np
import torch
from stable_baselines3 import PPO
from env import LiarDiceEnv
from rl_specialized.utils.state_encoder import create_state_encoder


class LearnedPolicy:
    def __init__(self, model_path=None, *, model=None):
        self.model = model if model is not None else PPO.load(str(model_path), device="cpu")
        self.model.policy.set_training_mode(False)
        self.encoder = create_state_encoder(num_players=2, dice_per_player=5)
        self.mapping = LiarDiceEnv(num_players=2, use_specialized_action_space=True)
        if self.model.action_space.n != self.mapping.action_space("player_0").n:
            raise ValueError("Incompatible action space")
        if self.model.observation_space["obs"].shape != (self.encoder.get_feature_size(),):
            raise ValueError("Incompatible state encoder")

    def distribution(self, observation):
        obs = {
            "obs": self.encoder.encode_observation(observation).astype(np.float32),
            "action_mask": self.mapping.get_action_mask(observation).astype(np.int8),
        }
        tensor, _ = self.model.policy.obs_to_tensor(obs)
        with torch.inference_mode():
            probabilities = self.model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()[0]
        ids = np.flatnonzero(obs["action_mask"])
        return [(self.mapping.action_to_object(int(i)), float(probabilities[i]))
                for i in sorted(ids, key=lambda i: -probabilities[i])]

    def get_action(self, observation):
        return self.distribution(observation)[0][0]
