import pickle
from collections import defaultdict

import numpy as np

with open("data/fdrl_experiences/leo_experiences.pkl", "rb") as f:
    experiences = pickle.load(f)

reward_by_action = defaultdict(list)
for leo_name, exps in experiences.items():
    for state, action, reward, next_state, done in exps:
        reward_by_action[action].append(reward)

for action, rewards in sorted(reward_by_action.items()):
    print(f"Action {action}: mean_reward={np.mean(rewards):.4f}, count={len(rewards)}")