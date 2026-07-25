import torch

from src.federated_learning.actor_critic_model import ActorCriticModel

model = ActorCriticModel(input_size=23, hidden_size=256, num_actions=4)
model.load_state_dict(torch.load("models/dqn_global.pth"))
model.eval()

# Sample a few real states from your leo_experiences.pkl
import pickle

with open("data/fdrl_experiences/leo_experiences.pkl", "rb") as f:
    experiences = pickle.load(f)

sample_states = []
for leo_name, exps in experiences.items():
    sample_states.extend([e[0] for e in exps[:50]])

states_t = torch.FloatTensor(sample_states)
logits, values = model(states_t)
probs = torch.softmax(logits, dim=-1)
print("Mean action probabilities across sampled states:", probs.mean(dim=0))
print("Argmax action counts:", torch.bincount(probs.argmax(dim=1), minlength=4))