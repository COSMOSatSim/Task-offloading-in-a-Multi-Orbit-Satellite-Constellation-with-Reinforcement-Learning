"""
FDRL inference engine for task offloading decisions.
Integrates with EdgeServer to provide offloading target selection.
"""

import logging
import os

import numpy as np
import torch

from .actor_critic_model import ActorCriticModel

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/fdrl_inference.log",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("FDRL")

class FDRLInference:
    """
    Uses trained DQN model to predict optimal task offloading target.
    Strictly handles application-layer decisions only.
    """
    
    ACTION_MAP = {
        0: "AP_LEO",      # Execute locally on AP LEO satellite
        1: "CLIENT_LEO", # Offload to another LEO satellite
        2: "FOG_MEO",    # Offload to MEO satellite
        3: "CLOUD_GEO"   # Offload to GEO satellite
    }
    
    def __init__(self, model_path, server_map, config):
        """
        Initialize FDRL inference engine.
        
        Args:
            model_path: Path to trained DQN model weights
            server_map: Dict of all EdgeServer objects {name: EdgeServer}
            config: Global configuration
        """
        self.model_path = model_path
        self.server_map = server_map
        self.config = config
        self.fl_config = config.get("federated_learning", {})
        
        # Model configuration
        model_config = {
            "input_size": self.fl_config.get("input_size", 23),
            "hidden_size": self.fl_config.get("hidden_size", 256),
            "num_actions": self.fl_config.get("output_size", 4)
        }
        
        # Initialize model
        self.model = ActorCriticModel(**model_config)
        self._load_model()
        
        # Build satellite type index
        self._build_satellite_info()
        
        # Feature normalization ranges (from config)
        self.feature_ranges = self.fl_config.get("feature_ranges", {})
    
    def _load_model(self):
        """Load model weights from file."""
        try:
            resolved_path = os.path.abspath(self.model_path)
            self.model.load_state_dict(torch.load(resolved_path))
            self.model.eval()
            print(f"[FDRL] Loaded model from {resolved_path}")
        except FileNotFoundError:
            print(f"[FDRL] Model file not found at: {os.path.abspath(self.model_path)}. Using random initialization.")
        except Exception as e:
            print(f"[FDRL] Error loading model from {self.model_path}: {e}. Using random initialization.")
    
    def _build_satellite_info(self):
        """Build lookup structures for satellite types and hierarchies."""
        from src.classes.StaticSatellite import get_satellite_type
        
        self.satellite_types = {}
        self.leo_servers = {}
        self.meo_servers = {}
        self.geo_servers = {}
        
        for name, server in self.server_map.items():
            sat_type = get_satellite_type(server.satellite)
            self.satellite_types[name] = sat_type
            
            if sat_type == "LEO":
                self.leo_servers[name] = server
            elif sat_type == "MEO":
                self.meo_servers[name] = server
            elif sat_type == "GEO":
                self.geo_servers[name] = server
    
    def _extract_features(self, task, current_server):
        """
        Extract feature vector for DQN state input.
        
        Features (23 dimensions):
        - Task features (10): type one-hot, weight, d_cpu, d_net, deadline, ram, disk
        - Server features (10): type one-hot, energy, queue lengths, cpu/net util
        - Network features (3): neighbor count, avg latency/bandwidth, time in orbit
        
        Args:
            task: Task object
            current_server: Current EdgeServer
            
        Returns:
            numpy array of shape (23,)
        """
        features = []
        
        # === Task Features (10) ===
        
        # Task type one-hot (4 types)
        task_types = ["CPU_Intensive", "CPU_and_Data_Intensive", "Generic_Service", "Batch"]
        features.extend([1.0 if t == task.task_type else 0.0 for t in task_types])
        
        # Normalize image size (weight)
        img_range = self.feature_ranges.get("image_size", [5000, 10000])
        features.append(self._normalize(task.weight, img_range[0], img_range[1]))
        
        # d_cpu (from task - need to extract from task attributes)
        d_cpu = getattr(task, "d_cpu", 0.5)
        d_cpu_range = self.feature_ranges.get("d_cpu", [0.01, 1.0])
        features.append(self._normalize(d_cpu, d_cpu_range[0], d_cpu_range[1]))
        
        # d_net (from task)
        d_net = getattr(task, "d_net", 0.5)
        d_net_range = self.feature_ranges.get("d_net", [0.01, 1.0])
        features.append(self._normalize(d_net, d_net_range[0], d_net_range[1]))
        
        # deadline
        deadline = getattr(task, "deadline", 10)
        deadline_range = self.feature_ranges.get("deadline", [0, 20])
        features.append(self._normalize(deadline, deadline_range[0], deadline_range[1]))
        
        # required_ram (if available)
        required_ram = getattr(task, "required_ram", 250)
        ram_range = self.feature_ranges.get("ram", [50, 500])
        features.append(self._normalize(required_ram, ram_range[0], ram_range[1]))
        
        # required_disk (if available)
        required_disk = getattr(task, "required_disk", 500)
        disk_range = self.feature_ranges.get("disk", [50, 1000])
        features.append(self._normalize(required_disk, disk_range[0], disk_range[1]))
        
        # === Server Features (10) ===
        
        # Satellite type one-hot (3 types: LEO, MEO, GEO)
        sat_type = self.satellite_types.get(current_server.name, "LEO")
        sat_types = ["LEO", "MEO", "GEO"]
        features.extend([1.0 if st == sat_type else 0.0 for st in sat_types])
        
        # Energy level (normalized by initial energy)
        initial_energy = self.config.get("initial_energy", 100000)
        features.append(current_server.energy / initial_energy)
        
        # CPU queue length (normalized)
        cpu_queue_len = len(current_server.cpu_dev.queue)
        queue_range = self.feature_ranges.get("queue_length", [0, 20])
        features.append(self._normalize(cpu_queue_len, queue_range[0], queue_range[1]))
        
        # NET queue length (normalized)
        net_queue_len = len(current_server.net_dev.queue)
        features.append(self._normalize(net_queue_len, queue_range[0], queue_range[1]))
        
        # CPU utilization (0-1)
        cpu_capacity = self.config.get("cpu_capacity_queue", 5)
        cpu_util = len(current_server.cpu_dev.users) / cpu_capacity if cpu_capacity > 0 else 0
        features.append(cpu_util)
        
        # NET utilization (0-1)
        net_capacity = self.config.get("net_capacity_queue", 5)
        net_util = len(current_server.net_dev.users) / net_capacity if net_capacity > 0 else 0
        features.append(net_util)
        
        # === Network Features (5) ===
        
        # Number of neighbors
        num_neighbors = len(current_server.neighbors)
        features.append(self._normalize(num_neighbors, 0, 50))
        
        # Average latency to neighbors
        if current_server.latency:
            avg_latency = np.mean(list(current_server.latency.values()))
        else:
            avg_latency = 0
        # Normalize latency (assume range 0-10 seconds for now)
        features.append(self._normalize(avg_latency, 0, 10))
        
        # Average bandwidth to neighbors
        if current_server.bandwidth:
            avg_bandwidth = np.mean(list(current_server.bandwidth.values()))
        else:
            avg_bandwidth = 0
        # Normalize bandwidth (assume range 0-10000 Mbps)
        features.append(self._normalize(avg_bandwidth, 0, 10000))
        
        # Elevation angle (normalized 0-90)
        features.append(current_server.elev_angle / 90.0)
        
        # Current time in simulation (normalized by duration)
        sim_duration = self.config.get("simulation_duration", 300)
        current_time = current_server.env.now if hasattr(current_server, "env") else 0
        features.append(current_time / sim_duration)
        
        return np.array(features)
    
    def _normalize(self, value, min_val, max_val):
        """Normalize value to [0, 1] range."""
        if max_val - min_val == 0:
            return 0.5
        return max(0.0, min(1.0, (value - min_val) / (max_val - min_val)))
    
    def _map_action_to_server(self, action_idx, current_server, neighbors):
        """
        Map action index to actual EdgeServer target.
        
        Action mapping:
        - 0 (AP_LEO): Return None (execute locally on AP LEO satellite)
        - 1 (CLIENT_LEO): Return another LEO satellite
        - 2 (FOG_MEO): Return MEO satellite
        - 3 (CLOUD_GEO): Return GEO satellite
        
        Args:
            action_idx: Action index (0-3)
            current_server: Current EdgeServer
            neighbors: Dict of neighboring EdgeServers
            
        Returns:
            EdgeServer target or None (for SELF)
        """
        if action_idx == 0:  # AP_LEO - execute locally
            return None
        
        # Get satellite type of current server
        current_type = self.satellite_types.get(current_server.name, "LEO")
        
        # For LEO deciding to offload to LEO neighbor
        if action_idx == 1 and current_type == "LEO":
            # Find LEO neighbors
            leo_neighbors = [n for n in neighbors.keys() if self.satellite_types.get(n.name, "LEO") == "LEO"]
            if leo_neighbors:
                # Return the LEO neighbor with lowest latency
                return self._get_nearest_server(current_server, leo_neighbors)
            # Fallback to any neighbor
            if neighbors:
                return self._get_nearest_server(current_server, list(neighbors.keys()))
        
        # For offloading to MEO
        if action_idx == 2:
            meo_neighbors = [n for n in neighbors.keys() if self.satellite_types.get(n.name, "LEO") == "MEO"]
            if meo_neighbors:
                return self._get_nearest_server(current_server, meo_neighbors)
        
        # For offloading to GEO
        if action_idx == 3:
            geo_neighbors = [n for n in neighbors.keys() if self.satellite_types.get(n.name, "LEO") == "GEO"]
            if geo_neighbors:
                return self._get_nearest_server(current_server, geo_neighbors)
        
        # Fallback: return nearest neighbor
        if neighbors:
            return self._get_nearest_server(current_server, list(neighbors.keys()))
        
        return None
    
    def _get_nearest_server(self, current_server, candidates):
        """Get the candidate server with lowest latency from current_server."""
        if not candidates:
            return None
        
        # If we have latency info, use it
        if hasattr(current_server, "latency") and current_server.latency:
            # Sort by latency (ascending)
            sorted_candidates = sorted(
                candidates,
                key=lambda s: current_server.latency.get(s, float("inf"))
            )
            return sorted_candidates[0] if sorted_candidates else None
        
        # Fallback: return first candidate
        return candidates[0]
    
    def predict_offloading_target(self, task, current_server, neighbors, is_training=False, epsilon=0.0):
        """
        Predict optimal offloading target for a task.
        
        This is the main method called by EdgeServer to decide where to offload.
        
        Args:
            task: Task object
            current_server: Current EdgeServer
            neighbors: Dict of neighboring EdgeServers
            is_training: Whether in training mode (enables exploration)
            epsilon: Exploration rate (overrides internal epsilon if provided)
            
        Returns:
            target: EdgeServer to offload to, or None (execute locally)
        """
        # Extract features
        state = self._extract_features(task, current_server)
        action_idx, _, _ = self.model.get_action(state, deterministic=not is_training)
        target = self._map_action_to_server(action_idx, current_server, neighbors)
        
        return action_idx, target
    
    def predict_with_fallback(self, task, current_server, neighbors):
        """
        Predict with fallback to heuristic if model not loaded.
        
        Args:
            task: Task object
            current_server: Current EdgeServer
            neighbors: Dict of neighboring EdgeServers
            
        Returns:
            target: EdgeServer to offload to, or None
        """
        try:
            return self.predict_offloading_target(task, current_server, neighbors)
        except Exception as e:
            print(f"[FDRL] Prediction failed: {e}. Falling back to heuristic.")
            # Fall back to existing heuristic
            return None
    
    def calculate_reward(self, task, current_server, target_server, env, action_idx=None):
        """
        Calculate reward for offloading decision.
        
        Reward = -(φ₁ × T_total + φ₂ × E_total)
        
        Where:
        - T_total: Predicted total time (processing + transmission)
        - E_total: Predicted total energy (CPU + network)
        - φ₁, φ₂: Weight coefficients from config
        - action_idx: Optional action index for logging
        """
        phi_1 = self.config.get("weight_energy", 0.7)
        phi_2 = self.config.get("weight_response", 0.3)
        
        # Get queueing delays
        if target_server is None:
            # Local execution
            W_cpu = current_server.W_cpu()
            W_net = current_server.W_net()
            T_processing = task.d_cpu
            T_transmission = 0
            T_queue = W_cpu + W_net
        else:
            # Remote execution
            W_cpu_remote = target_server.W_cpu()
            W_net_remote = target_server.W_net()
            T_processing = task.d_cpu
            T_transmission = self._estimate_transmission_time(task, current_server, target_server)
            T_queue = W_cpu_remote + W_net_remote
        
        T_total = T_processing + T_transmission + T_queue

        # Add penalty if local queue is full and we chose local
        if target_server is None:
            if len(current_server.cpu_dev.queue) >= current_server._cpu_capacity:
                return -1.0  # Force offloading when queue is full

        # Calculate predicted time
        if target_server is None:
            # Local execution
            T_processing = task.d_cpu  # CPU time
            T_transmission = 0  # No transmission
        else:
            # Remote execution
            T_processing = task.d_cpu
            # Estimate transmission time based on latency and bandwidth
            T_transmission = self._estimate_transmission_time(task, current_server, target_server)
        
        T_total = T_processing + T_transmission
        
        # Energy calculation
        if target_server is None:
            E_cpu = current_server.compute_execution_energy(task.d_cpu, current_server.C_sen)
            E_net = 0
        else:
            E_cpu = target_server.compute_execution_energy(task.d_cpu, target_server.C_sen)
            E_net = self._estimate_routing_energy(task.weight, current_server, target_server)
        
        E_total = E_cpu + E_net
        
        # Add penalty if local queue is full and we chose local
        if target_server is None and action_idx == 0:
            if len(current_server.cpu_dev.queue) >= current_server._cpu_capacity:
                return -1.0  # Force offloading when queue is full
        
        # Add penalty for exceeding the deadline
        if T_total > task.deadline:
            return -1.0

        reward = -(phi_1 * T_total + phi_2 * E_total)
        logger.info(f"action={action_idx if target_server else 0} T_total={T_total:.4f} E_total={E_total:.4f} "f"T_transmission={T_transmission:.4f} E_net={E_net:.4f}")
        return reward / 1000.0
    
    def _estimate_transmission_time(self, task, current_server, target_server):
        """Estimate transmission time for a task."""
        # Use latency if available
        if hasattr(current_server, "latency") and target_server.name in current_server.latency:
            latency = current_server.latency[target_server]
            # Convert image size to bytes and estimate time
            image_size_bytes = task.weight * 1024 * 1024  # MB to bytes
            bandwidth = current_server.bandwidth.get(target_server, 1000)  # Mbps
            bandwidth_bps = bandwidth * 1024 * 1024  # Mbps to bps
            transmission_time = image_size_bytes / bandwidth_bps if bandwidth_bps > 0 else 0
            # Match the simulator's exact expected_completion_time calculation
            return latency + (2.0 * transmission_time)
        
        # Fallback: use a default value
        return 0.1
    
    def _estimate_routing_energy(self, image_size_MB, current_server, target_server):
        """Estimate routing energy for transmitting data."""
        Ptrasm = self.config.get("Ptrasm", 1.0)
        if hasattr(current_server, "bandwidth") and target_server.name in current_server.bandwidth:
            bandwidth = current_server.bandwidth[target_server]  # Mbps
            bandwidth_bps = bandwidth * 1024 * 1024  # Mbps to bps
            file_size_bytes = image_size_MB * 1024 * 1024  # MB to bytes
            return current_server.compute_routing_energy(file_size_bytes, bandwidth_bps, Ptrasm)
        
        # Fallback
        return 0.0