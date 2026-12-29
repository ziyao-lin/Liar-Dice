"""Optional warm start from the existing probabilistic rule policy.

Labels come from the teacher's observation, never the true opposing hand.
The rollout policy varies to expose a wider range of legal game states.
"""
import numpy as np
import torch
from agents.basic_agent import ProbabilisticBasicAgent
from env import LiarDiceEnv
from offline_eval import make_agent
from rl_specialized.utils.state_encoder import create_state_encoder


def warm_start(model, *, seed, samples=16000, epochs=12):
    rng = np.random.default_rng(seed)
    teacher = ProbabilisticBasicAgent("teacher", 2)
    encoder = create_state_encoder(num_players=2, dice_per_player=5)
    env = LiarDiceEnv(num_players=2, use_specialized_action_space=True)
    action_ids = {env.action_to_object(i): i for i in range(model.action_space.n)}
    obs, masks, labels = [], [], []
    games = 0
    while len(labels) < samples:
        deal = int(rng.integers(0, 800000))
        env.reset(seed=deal)
        agents = {p: make_agent(str(rng.choice(["random", "conservative", "aggressive", "probabilistic"])),
                                p, deal+i) for i,p in enumerate(env.possible_agents)}
        for _ in range(40):
            seat = env.agent_selection
            raw = env.observe(seat)
            label = teacher.get_action(raw)
            mask = env.get_action_mask(raw)
            ident = action_ids.get(label)
            if ident is not None and mask[ident]:
                obs.append(encoder.encode_observation(raw))
                masks.append(mask)
                labels.append(ident)
                if len(labels) >= samples:
                    break
            action = label if rng.random() < .65 else agents[seat].get_action(raw)
            env.step(action)
            if all(env.terminations.values()):
                break
        games += 1
    obs = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    masks = torch.as_tensor(np.asarray(masks), dtype=torch.int8)
    labels = torch.as_tensor(labels, dtype=torch.long)
    model.policy.set_training_mode(True)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=.001)
    for epoch in range(epochs):
        correct = 0
        for indices in rng.permutation(samples).reshape(-1, 128) if samples % 128 == 0 else np.array_split(rng.permutation(samples), (samples+127)//128):
            d = model.policy.get_distribution({"obs": obs[indices], "action_mask": masks[indices]})
            loss = -d.log_prob(labels[indices]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += int((d.distribution.probs.argmax(1)==labels[indices]).sum())
        print(f"imitation epoch {epoch+1}: training agreement={correct/samples:.3f}", flush=True)
    model.policy.set_training_mode(False)
    return {"teacher": "ProbabilisticBasicAgent", "samples": samples, "epochs": epochs,
            "rollout_games": games, "training_agreement": correct/samples,
            "data_seed": seed, "not_a_test_metric": True}
