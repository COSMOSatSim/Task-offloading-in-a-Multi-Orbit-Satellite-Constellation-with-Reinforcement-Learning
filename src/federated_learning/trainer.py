"""
Hierarchical FDRL training modules.
Implements LEO trainers, MEO aggregators, and GEO aggregators.
"""

import os
import logging
import pickle
import csv
from collections import defaultdict

import numpy as np
import torch
from torch import nn, optim

from .actor_critic_model import ActorCriticModel
from .replay_buffer import ReplayBuffer

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/fdrl_training.log",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("FDRL")

# Global functions for FDRL data collection

def setup_fdrl_collection(server_map, config):
    """Initialize FDRL data collection."""
    from src.core import globals
    from src.federated_learning.replay_buffer import ReplayBuffer
    
    # Check if buffer already exists to allow accumulation across seeds
    if not hasattr(globals, "fdrl_experience_buffer"):
        globals.fdrl_experience_buffer = ReplayBuffer(
            capacity=config.get("federated_learning", {}).get("replay_buffer_capacity", 100000)
        )
        globals.fdrl_leo_experiences = {}
        print("[FDRL] Experience collection initialized (New Buffer)")
    else:
        print(f"[FDRL] Retaining existing buffer with {len(globals.fdrl_experience_buffer)} experiences")


def save_fdrl_experiences(config):
    """Save collected experiences to file."""
    from src.core import globals
    
    if not hasattr(globals, "fdrl_experience_buffer"):
        print("[FDRL] No experience buffer found")
        return
    
    fl_config = config.get("federated_learning", {})
    data_dir = fl_config.get("data_dir", "data/fdrl_experiences")
    filename = fl_config.get("experience_file", "experiences.pkl")
    
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, filename)
    
    globals.fdrl_experience_buffer.save(filepath)
    print(f"[FDRL] Saved {len(globals.fdrl_experience_buffer)} experiences to {filepath}")
    
    # Also save per-LEO experiences if available
    if hasattr(globals, "fdrl_leo_experiences"):
        leo_filepath = os.path.join(data_dir, "leo_experiences.pkl")
        with open(leo_filepath, "wb") as f:
            pickle.dump(globals.fdrl_leo_experiences, f)
        print(f"[FDRL] Saved LEO-specific experiences to {leo_filepath}")


class LEOTrainer:
    """
    Local DQN trainer on LEO satellites.
    Collects experiences and trains local model.
    """
    
    def __init__(self, leo_name, model_config, config):
        """
        Initialize LEO trainer.
        
        Args:
            leo_name: Name of the LEO satellite
            model_config: Dict with input_size, hidden_size, num_actions
            config: Global FDRL configuration
        """
        self.leo_name = leo_name
        self.config = config
        
        # Initialize model
        self.model = ActorCriticModel(**model_config)
        
        # Training setup
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.get("learning_rate", 0.001)
        )
        # LOSS !!!
        self.loss_fn = nn.SmoothL1Loss()
        
        # Replay buffer
        buffer_capacity = config.get("replay_buffer_capacity", 10000)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
        # Training parameters
        self.batch_size = config.get("batch_size", 64)
        self.gamma = config.get("gamma", 0.99)  # Discount factor
        
        # Statistics
        self.total_experiences = 0
        self.training_steps = 0
    
    def add_experience(self, state, action, reward, next_state, done):
        """Add experience to replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.total_experiences += 1
    
    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0.0, []

        batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.LongTensor(np.array(actions))
        rewards_t = torch.FloatTensor(np.array(rewards))
        next_states_t = torch.FloatTensor(np.array(next_states))
        dones_t = torch.FloatTensor(np.array(dones))

        logits, values = self.model(states_t)
        _, next_values = self.model(next_states_t)
        values = values.squeeze(1)
        next_values = next_values.squeeze(1)

        advantages = rewards_t + self.gamma * next_values * (1 - dones_t) - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-4)

        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions_t)
        entropy = dist.entropy().mean()

        actor_loss = -(log_probs * advantages.detach()).mean()
        critic_loss = advantages.pow(2).mean()
        loss = actor_loss + 0.25 * critic_loss - 0.2 * entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.training_steps += 1

        return loss.item(), actions.tolist() if hasattr(actions, "tolist") else list(actions)
    
    def get_model_weights(self):
        """Get current model weights."""
        return self.model.state_dict()
    
    def set_model_weights(self, weights):
        """Set model weights (from aggregation)."""
        self.model.load_state_dict(weights)
    
    def get_action(self, state, deterministic=False):
        """Get action using the actor-critic's policy (stochastic during training, greedy at inference)."""
        action_idx, log_prob, value = self.model.get_action(state, deterministic=deterministic)
        return action_idx
    
    def train(self, num_steps):
        """Train for a specified number of steps."""
        losses = []
        for _ in range(num_steps):
            if len(self.replay_buffer) >= self.batch_size:
                loss = self.train_step()
                losses.append(loss)
        return losses


class MEOAggregator:
    """
    MEO-level aggregator for LEO models.
    Performs FedAvg across assigned LEO satellites.
    """
    
    def __init__(self, meo_name, model_config, config):
        """
        Initialize MEO aggregator.
        
        Args:
            meo_name: Name of the MEO satellite
            model_config: Dict with model parameters
            config: Global FDRL configuration
        """
        self.meo_name = meo_name
        self.config = config
        self.model_config = model_config
        
        # Reference model
        self.model = ActorCriticModel(**model_config)
        
        # Client LEOs
        self.leo_clients = {}  # {leo_name: LEOTrainer}
        self.leo_weights = defaultdict(int)  # Track data sizes for weighting
    
    def add_leo_client(self, leo_trainer):
        """Register a LEO satellite client."""
        self.leo_clients[leo_trainer.leo_name] = leo_trainer
    
    def aggregate(self, method="fedavg"):
        """
        Aggregate models from all LEO clients.
        
        Args:
            method: Aggregation method ("fedavg", "weighted", "equal")
        
        Returns:
            Aggregated model weights
        """
        if not self.leo_clients:
            return self.model.state_dict()
        
        # Collect all weights
        client_weights = [client.get_model_weights() for client in self.leo_clients.values()]
        
        if method == "fedavg":
            # Standard Federated Averaging
            return self._federated_average(client_weights)
        if method == "weighted":
            # Weight by number of experiences
            weights = [client.total_experiences for client in self.leo_clients.values()]
            return self._weighted_average(client_weights, weights)
        # Equal weighting
        return self._equal_average(client_weights)
    
    def _federated_average(self, weights_list):
        """Standard FedAvg: average all parameters."""
        aggregated = {}
        for key in weights_list[0].keys():
            stacked = torch.stack([w[key] for w in weights_list])
            aggregated[key] = torch.mean(stacked, dim=0)
        return aggregated
    
    def _weighted_average(self, weights_list, client_weights):
        """Weighted average based on client data sizes."""
        total = sum(client_weights)
        if total == 0:
            return self._equal_average(weights_list)
        
        normalized_weights = [w / total for w in client_weights]
        aggregated = {}
        for key in weights_list[0].keys():
            stacked = torch.stack([w[key] for w in weights_list])
            weighted = stacked * torch.tensor(normalized_weights, dtype=torch.float32).view(-1, 1)
            aggregated[key] = torch.sum(weighted, dim=0)
        return aggregated
    
    def _equal_average(self, weights_list):
        """Simple equal average."""
        return self._federated_average(weights_list)
    
    def distribute_to_leo(self, aggregated_weights):
        """Distribute aggregated weights back to LEO clients."""
        for client in self.leo_clients.values():
            client.set_model_weights(aggregated_weights)
    
    def get_model_weights(self):
        """Get current MEO model weights."""
        return self.model.state_dict()


class GEOAggregator:
    """
    GEO-level aggregator for MEO models.
    Performs global aggregation and distribution.
    """
    
    def __init__(self, geo_name, model_config, config):
        """
        Initialize GEO aggregator.
        
        Args:
            geo_name: Name of the GEO satellite
            model_config: Dict with model parameters
            config: Global FDRL configuration
        """
        self.geo_name = geo_name
        self.config = config
        self.model_config = model_config
        
        # Global model
        self.global_model = ActorCriticModel(**model_config)
        
        # Client MEOs
        self.meo_clients = {}  # {meo_name: MEOAggregator}
    
    def add_meo_client(self, meo_aggregator):
        """Register a MEO satellite client."""
        self.meo_clients[meo_aggregator.meo_name] = meo_aggregator
    
    def aggregate_global(self, method="fedavg"):
        """
        Aggregate all MEO models into global model.
        
        Args:
            method: Aggregation method
        
        Returns:
            Global model weights
        """
        if not self.meo_clients:
            return self.global_model.state_dict()
        
        # Get aggregated weights from each MEO
        meo_weights = [meo.model.state_dict() for meo in self.meo_clients.values()]
        
        # Aggregate
        aggregated = {}
        for key in meo_weights[0].keys():
            stacked = torch.stack([w[key] for w in meo_weights])
            aggregated[key] = torch.mean(stacked, dim=0)
        
        self.global_model.load_state_dict(aggregated)
        return aggregated
    
    def distribute_global(self):
        """Distribute global model to all MEO clients."""
        global_weights = self.global_model.state_dict()
        for meo in self.meo_clients.values():
            meo.model.load_state_dict(global_weights)
            meo.distribute_to_leo(global_weights)
    
    def save_model(self, path):
        """Save global model to file."""
        # Ensure directory exists
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(self.global_model.state_dict(), path)
    
    def load_model(self, path):
        """Load global model from file."""
        self.global_model.load_state_dict(torch.load(path))
    
    def get_model_weights(self):
        """Get current global model weights."""
        return self.global_model.state_dict()


class FDRLOrchestrator:
    """
    Orchestrates hierarchical FDRL training across all satellites.
    Manages LEO<->MEO<->GEO hierarchy and training rounds.
    """
    
    def __init__(self, config):
        """
        Initialize orchestrator.
        
        Args:
            config: Global configuration dict
        """
        self.config = config
        self.fl_config = config.get("federated_learning", {})
        
        # Model configuration
        self.model_config = {
            "input_size": self.fl_config.get("input_size", 23),
            "hidden_size": self.fl_config.get("hidden_size", 64),
            "num_actions": self.fl_config.get("output_size", 4)
        }
        
        # Initialize layers
        self.leo_trainers = {}  # {leo_name: LEOTrainer}
        self.meo_aggregators = {}  # {meo_name: MEOAggregator}
        self.geo_aggregators = {}  # {geo_name: GEOAggregator}
        
        # Hierarchy configuration
        self.leo_per_meo = self.fl_config.get("leo_per_meo", 4)
        self.meo_per_geo = self.fl_config.get("meo_per_geo", 3)
    
    def create_hierarchy(self, leo_names, meo_names, geo_names):
        """
        Create the hierarchical structure.
        
        Args:
            leo_names: List of LEO satellite names
            meo_names: List of MEO satellite names
            geo_names: List of GEO satellite names
        """
        # Create LEO trainers
        for name in leo_names:
            self.leo_trainers[name] = LEOTrainer(name, self.model_config, self.fl_config)
        
        # Create MEO aggregators
        for name in meo_names:
            self.meo_aggregators[name] = MEOAggregator(name, self.model_config, self.fl_config)
        
        # Create GEO aggregators
        for name in geo_names:
            self.geo_aggregators[name] = GEOAggregator(name, self.model_config, self.fl_config)
        
        # Assign LEOs to MEOs (round-robin)
        meo_list = list(meo_names)
        for i, leo_name in enumerate(leo_names):
            meo_idx = i % len(meo_list)
            meo_name = meo_list[meo_idx]
            self.meo_aggregators[meo_name].add_leo_client(self.leo_trainers[leo_name])
        
        # Assign MEOs to GEOs (round-robin)
        geo_list = list(geo_names)
        for i, meo_name in enumerate(meo_names):
            geo_idx = i % len(geo_list)
            geo_name = geo_list[geo_idx]
            self.geo_aggregators[geo_name].add_meo_client(self.meo_aggregators[meo_name])
    
    def run_training_round(self, round_num=None):
        """
        Execute one complete round of hierarchical FDRL training.
        
        Steps:
        1. LEO local training
        2. LEO -> MEO model upload
        3. MEO aggregation
        4. MEO -> GEO model upload
        5. GEO global aggregation
        6. GEO -> all satellites distribution
        """
        from collections import Counter
        round_losses = []
        action_counts = Counter()

        # Step 1: LEO local training
        for leo_name, trainer in self.leo_trainers.items():
            # Train for configured number of steps
            num_steps = self.fl_config.get("local_training_steps", 100)
            for _ in range(num_steps):
                if len(trainer.replay_buffer) >= trainer.batch_size:
                    loss, batch_actions = trainer.train_step()
                    round_losses.append(loss)
                    action_counts.update(batch_actions)
                    
        # Step 2 & 3: LEO -> MEO upload and aggregate
        for meo_name, meo in self.meo_aggregators.items():
            aggregated_weights = meo.aggregate(method=self.fl_config.get("aggregation_type", "fedavg"))
            meo.model.load_state_dict(aggregated_weights)
            meo.distribute_to_leo(aggregated_weights)
        
        # Step 4 & 5: MEO -> GEO upload and aggregate
        for geo_name, geo in self.geo_aggregators.items():
            geo.aggregate_global(method=self.fl_config.get("aggregation_type", "fedavg"))
        
        # Step 6: Global distribution (handled by GEO)
        # Each GEO distributes to its MEOs, which distribute to LEOs
        for geo in self.geo_aggregators.values():
            geo.distribute_global()

        avg_loss = sum(round_losses) / len(round_losses) if round_losses else float("inf")

        total_actions = sum(action_counts.values())
        if total_actions > 0:
            distribution_str = ", ".join(
                f"action_{action}: {count} ({count / total_actions:.1%})"
                for action, count in sorted(action_counts.items())
            )
        else:
            distribution_str = "no actions recorded"

        logger.info(
            f"Round {round_num if round_num is not None else '?'} | "
            f"Avg Loss: {avg_loss:.6f} | "
            f"Actions: {distribution_str}"
        )

        return avg_loss
    
    def run_training(self, num_rounds):
        """Run multiple training rounds with Early Stopping."""
        best_loss = float("inf")
        patience_counter = 0
        patience_limit = self.config.get("patience_limit", 30)
        best_weights = None
        loss_history = []

        logger.info(f"Starting training for {num_rounds} rounds (patience_limit={patience_limit})")

        for round_num in range(num_rounds):
            print(f"\nTraining round {round_num + 1}/{num_rounds}")
            avg_loss = self.run_training_round()
            loss_history.append((round_num + 1, avg_loss))
            print(f"  Average Loss: {avg_loss:.6f}")

            # Early Stopping Check
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                
                # Save the best model weights in memory
                if self.geo_aggregators:
                    first_geo = next(iter(self.geo_aggregators.values()))
                    best_weights = first_geo.get_model_weights()
                    print(f"  [*] New best model found! Loss: {best_loss:.6f}")
                    logger.info(f"  [*] New best model found! Loss: {best_loss:.6f}")
            else:
                patience_counter += 1
                print(f"  [!] No improvement. Early stopping patience: {patience_counter}/{patience_limit}")
                logger.info(f"  [!] No improvement. Early stopping patience: {patience_counter}/{patience_limit}")

            if patience_counter >= patience_limit:
                print(f"\nEarly stopping triggered at round {round_num + 1}. Halting training.")
                logger.info(f"Early stopping triggered at round {round_num + 1}. Halting training.")
                # Restore the best weights before exiting
                if best_weights and self.geo_aggregators:
                    first_geo = next(iter(self.geo_aggregators.values()))
                    first_geo.global_model.load_state_dict(best_weights)
                    first_geo.distribute_global()
                    print("  Restored best model weights.")
                    logger.info("  Restored best model weights.")
                break
        
        logger.info("Training complete.")
    
    def save_global_model(self, path):
        """Save global model (pick first GEO)."""
        if self.geo_aggregators:
            first_geo = next(iter(self.geo_aggregators.values()))
            first_geo.save_model(path)
    
    def load_global_model(self, path):
        """Load global model and distribute."""
        if self.geo_aggregators:
            first_geo = next(iter(self.geo_aggregators.values()))
            first_geo.load_model(path)
            first_geo.distribute_global()
    
    def get_leo_trainer(self, leo_name):
        """Get LEO trainer by name."""
        return self.leo_trainers.get(leo_name)
    
    def add_experience_to_leo(self, leo_name, state, action, reward, next_state, done):
        """Add experience to a specific LEO trainer."""
        trainer = self.leo_trainers.get(leo_name)
        if trainer:
            trainer.add_experience(state, action, reward, next_state, done)
    
    def get_satellite_names(self):
        """Get all satellite names in the hierarchy."""
        return {
            "leo": list(self.leo_trainers.keys()),
            "meo": list(self.meo_aggregators.keys()),
            "geo": list(self.geo_aggregators.keys())
        }