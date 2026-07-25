import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical


class ActorCriticModel(nn.Module):
    def __init__(self, input_size=23, hidden_size=256, num_actions=4):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.policy_head = nn.Linear(hidden_size, num_actions)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.policy_head(x)
        # clamp(-10, 10) still allows a very confident policy but prevents the 2e-15-level collapse 
        logits = torch.clamp(logits, min=-10.0, max=10.0)
        value = self.value_head(x)
        return logits, value

    def get_action(self, state, deterministic=False):
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0)
        logits, value = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            action = dist.sample()
        return action.item(), dist.log_prob(action), value

    def save_model(self, filepath):
        torch.save(self.state_dict(), filepath)

    def load_model(self, filepath):
        self.load_state_dict(torch.load(filepath))
        self.eval()