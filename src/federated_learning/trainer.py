"""
Hierarchical FDRL training modules.
Implements LEO trainers, MEO aggregators, and GEO aggregators.
"""

import os
import pickle
from collections import defaultdict

import numpy as np
import torch
from torch import nn, optim

from .dqn_model import DQNModel
from .replay_buffer import ReplayBuffer

# Global functions for FDRL data collection

def setup_fdrl_collection(server_map, config):
    """Initialize FDRL data collection."""
    from src.core import globals
    from src.federated_learning.replay_buffer import ReplayBuffer
    fl_config = config.get("federated_learning", {})

    # Check if buffer already exists to allow accumulation across seeds
    if not hasattr(globals, "fdrl_experience_buffer"):
        globals.fdrl_experience_buffer = ReplayBuffer(
            capacity = fl_config.get("experience_collection_buffer_capacity", 100000)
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
        self.model = DQNModel(**model_config)
        self.target_model = DQNModel(**model_config)
        self.target_model.load_state_dict(self.model.state_dict())
        
        # Training setup
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.get("learning_rate", 0.001)
        )
        # LOSS !!!
        self.loss_fn = nn.SmoothL1Loss()
        
        # Replay buffer
        fl_config = config.get("federated_learning", {})
        buffer_capacity = fl_config.get("replay_buffer_capacity", 10000)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        
        # Training parameters
        self.batch_size = config.get("batch_size", 64)
        self.gamma = config.get("gamma", 0.99)  # Discount factor
        self.epsilon = config.get("epsilon_start", 1.0)  # Initial exploration
        self.epsilon_min = config.get("epsilon_min", 0.01)
        self.epsilon_decay = config.get("epsilon_decay", 0.995)
        self.target_update_freq = config.get("target_update_freq", 10)
        
        # Statistics
        self.total_experiences = 0
        self.training_steps = 0
    
    def add_experience(self, state, action, reward, next_state, done):
        """Add experience to replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.total_experiences += 1
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def train_step(self):
        """
        Perform one training step on a batch from replay buffer.
        
        Returns:
            loss: Training loss for this step
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        
        # Sample batch
        batch = self.replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(np.array(states))
        actions_tensor = torch.LongTensor(np.array(actions))
        rewards_tensor = torch.FloatTensor(np.array(rewards))
        next_states_tensor = torch.FloatTensor(np.array(next_states))
        dones_tensor = torch.FloatTensor(np.array(dones))
        
        # Current Q-values
        current_q = self.model(states_tensor).gather(1, actions_tensor.unsqueeze(1))
        
        # Next Q-values (from target model)
        with torch.no_grad():
            next_q = self.target_model(next_states_tensor).max(1)[0]
            target_q = rewards_tensor + self.gamma * next_q * (1 - dones_tensor)
        
        # Compute loss
        loss = self.loss_fn(current_q.squeeze(), target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()

        # --- FIX: Clip gradients to prevent NaN weight explosion ---
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        self.optimizer.step()
        
        self.training_steps += 1
        
        # Update target model periodically
        if self.training_steps % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        
        return loss.item()
    
    def get_model_weights(self):
        """Get current model weights."""
        return self.model.state_dict()
    
    def set_model_weights(self, weights):
        """Set model weights (from aggregation)."""
        self.model.load_state_dict(weights)
        self.target_model.load_state_dict(weights)
    
    def get_action(self, state, epsilon=None):
        """Get action using model's epsilon-greedy policy."""
        if epsilon is None:
            epsilon = self.epsilon
        return self.model.get_action(state, epsilon=epsilon)
    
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
        self.model = DQNModel(**model_config)
        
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
        self.global_model = DQNModel(**model_config)
        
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
    
    def run_training_round(self):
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
        round_losses = []

        # Step 1: LEO local training
        for leo_name, trainer in self.leo_trainers.items():
            # Train for configured number of steps
            num_steps = self.fl_config.get("local_training_steps", 100)
            for _ in range(num_steps):
                if len(trainer.replay_buffer) >= trainer.batch_size:
                    loss = trainer.train_step()
                    round_losses.append(loss)
        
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
            
        # --- Calculate and return average loss ---
        avg_loss = sum(round_losses) / len(round_losses) if round_losses else float("inf")
        return avg_loss
    
    def run_training(self, num_rounds):
        """Run multiple training rounds with Early Stopping."""
        best_loss = float("inf")
        patience_counter = 0
        patience_limit = self.fl_config.get("patience_limit")
        best_weights = None

        for round_num in range(num_rounds):
            print(f"\nTraining round {round_num + 1}/{num_rounds}")
            avg_loss = self.run_training_round()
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
            else:
                patience_counter += 1
                print(f"  [!] No improvement. Early stopping patience: {patience_counter}/{patience_limit}")

            if patience_counter >= patience_limit:
                print(f"\nEarly stopping triggered at round {round_num + 1}. Halting training.")
                # Restore the best weights before exiting
                if best_weights and self.geo_aggregators:
                    first_geo = next(iter(self.geo_aggregators.values()))
                    first_geo.global_model.load_state_dict(best_weights)
                    first_geo.distribute_global()
                    print("  Restored best model weights.")
                break
    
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