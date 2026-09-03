"""
Simple rule-based baseline heuristic for task offloading decisions.

No training, just static rules for comparison against FDRL and other approaches.
"""

import csv
import os
from src.classes.StaticSatellite import get_satellite_type


class BaselineHeuristic:
    
    ACTION_MAP = {
        0: "AP_LEO",      # Execute locally on AP LEO satellite
        1: "CLIENT_LEO", # Offload to another LEO satellite
        2: "FOG_MEO",    # Offload to MEO satellite
        3: "CLOUD_GEO"   # Offload to GEO satellite
    }
    
    def __init__(self, server_map, config):
        """
        Initialize baseline heuristic.
        
        Args:
            server_map: Dict of all EdgeServer objects {name: EdgeServer}
            config: Global configuration dict
        """
        self.server_map = server_map
        self.config = config
        self._build_satellite_info()
        self._init_workload_tracking()
        self.rr_indices = {"LEO": 0, "MEO": 0, "GEO": 0}
    
    def _build_satellite_info(self):
        """Classify all servers by type and role."""
        self.satellite_types = {}
        self.ap_leo_servers = {}
        self.client_leo_servers = {}
        self.meo_servers = {}
        self.geo_servers = {}
        
        for name, server in self.server_map.items():
            sat_type = get_satellite_type(server.satellite)
            self.satellite_types[name] = sat_type
            
            if sat_type == "LEO":
                if server.is_acc_point:
                    self.ap_leo_servers[name] = server
                else:
                    self.client_leo_servers[name] = server
            elif sat_type == "MEO":
                self.meo_servers[name] = server
            elif sat_type == "GEO":
                self.geo_servers[name] = server
        
        print(f"[BaselineHeuristic] Classified {len(self.server_map)} servers:")
        print(f"  AP_LEO: {len(self.ap_leo_servers)}, CLIENT_LEO: {len(self.client_leo_servers)}")
        print(f"  MEO: {len(self.meo_servers)}, GEO: {len(self.geo_servers)}")
    
    def _init_workload_tracking(self):
        """Initialize counters for AP LEO workload cap."""
        self.ap_leo_task_count = {}
        self.total_task_count = 0
    
    def predict_offloading_target(self, task, current_server, neighbors):
        """
        Predict offloading target using layered round-robin:
        1. Randomly select a layer (LEO, MEO, GEO) with equal probability
        2. Filter candidates to satellites of that layer
        3. Apply round-robin selection within that layer
        """

        import random

        # All available candidates
        all_candidates = [current_server] + list(neighbors.keys())

        # Randomly select a layer with equal probability
        selected_layer = random.choice(["LEO", "MEO", "GEO"])
        self.last_attempted_layer = selected_layer

        # Filter candidates to satellites of the selected layer only (excluding local)
        layer_candidates = [
            c for c in all_candidates
            if self.satellite_types.get(c.name, "LEO") == selected_layer and c != current_server
        ]

        if not layer_candidates:
            return None

        # Apply round-robin within the layer candidates
        target = layer_candidates[self.rr_indices[selected_layer] % len(layer_candidates)]
        self.rr_indices[selected_layer] += 1

        return target

    def _select_best_server(self, current_server, neighbors, target_type):
        """
        Select best server of specified type.
        
        Args:
            current_server: Current EdgeServer
            neighbors: Dict of neighboring EdgeServers
            target_type: "GEO" or "MEO"
            
        Returns:
            EdgeServer or None
        """
        # First, check neighbors for the target type
        for neighbor in neighbors.keys():
            neighbor_name = neighbor.name
            if self.satellite_types.get(neighbor_name) == target_type:
                return neighbor
        
        # If no neighbor of target type, check all servers of that type
        target_servers = {
            "GEO": self.geo_servers,
            "MEO": self.meo_servers,
        }.get(target_type, {})
        
        if target_servers:
            # Return the one with lowest latency from current_server
            return self._get_nearest_server(current_server, list(target_servers.values()))
        
        # Fallback: return None (execute locally)
        return None
    
    def _select_best_leo(self, current_server, neighbors):
        """
        Select best LEO server, respecting AP LEO cap.
        
        Args:
            current_server: Current EdgeServer
            neighbors: Dict of neighboring EdgeServers
            
        Returns:
            EdgeServer or None (execute locally)
        """
        current_name = current_server.name
        current_type = self.satellite_types.get(current_name, "LEO")
        current_is_ap = current_server.is_acc_point
        
        # If current is AP LEO and under cap, we can execute locally
        if current_type == "LEO" and current_is_ap:
            if self.can_assign_to_ap_leo(current_server):
                return None  # None means execute locally
        
        # Collect all LEO candidates
        leo_candidates = []
        
        # Check neighbors first
        for neighbor in neighbors.keys():
            neighbor_name = neighbor.name
            if self.satellite_types.get(neighbor_name) == "LEO":
                leo_candidates.append(neighbor)
        
        # Also include all LEO servers (for direct access)
        all_leo = list(self.ap_leo_servers.values()) + list(self.client_leo_servers.values())
        for server in all_leo:
            if server not in leo_candidates and server != current_server:
                leo_candidates.append(server)
        
        # Also include current server if it's a LEO
        if current_type == "LEO" and current_server not in leo_candidates:
            leo_candidates.append(current_server)
        
        # Filter by AP LEO cap
        valid_candidates = []
        for candidate in leo_candidates:
            if self.satellite_types.get(candidate.name, "LEO") == "LEO":
                if candidate.is_acc_point:
                    if self.can_assign_to_ap_leo(candidate):
                        valid_candidates.append(candidate)
                else:
                    valid_candidates.append(candidate)
        
        if valid_candidates:
            # Return nearest valid LEO
            return self._get_nearest_server(current_server, valid_candidates)
        
        # If no valid LEO found (all AP LEOs at cap), return None for local
        # This means execute locally even if it's an AP LEO over cap
        return None
    
    def _get_nearest_server(self, current_server, candidates):
        """
        Get the candidate server with lowest latency from current_server.
        
        Args:
            current_server: Current EdgeServer
            candidates: List of candidate EdgeServers
            
        Returns:
            EdgeServer or None
        """
        if not candidates:
            return None
        
        if hasattr(current_server, 'latency') and current_server.latency:
            # Sort by latency (ascending)
            sorted_candidates = sorted(
                candidates,
                key=lambda s: current_server.latency.get(s, float("inf"))
            )
            return sorted_candidates[0] if sorted_candidates else None
        
        # Fallback: return first candidate
        return candidates[0]
    
    def record_task_assignment(self, server):
        """
        Update workload counters after task assignment.
        
        Call this when a task is successfully assigned to a server.
        
        Args:
            server: EdgeServer that received the task
        """
        server_name = server.name
        server_type = self.satellite_types.get(server_name, "LEO")
        
        # Only track AP LEO assignments
        if server_type == "LEO" and server.is_acc_point:
            self.ap_leo_task_count[server_name] = self.ap_leo_task_count.get(server_name, 0) + 1
        
        self.total_task_count += 1
    
    def can_assign_to_ap_leo(self, ap_leo_server):
        """
        Check if AP LEO can accept more tasks (10% cap).
        
        Args:
            ap_leo_server: EdgeServer (must be AP LEO)
            
        Returns:
            bool: True if under cap, False if at or over cap
        """
        # Always allow if no tasks assigned yet
        if self.total_task_count == 0:
            return True
        
        server_name = ap_leo_server.name
        ap_count = self.ap_leo_task_count.get(server_name, 0)
        
        # Check if adding one more would exceed 10%
        future_total = self.total_task_count + 1
        future_ap_count = ap_count + 1
        
        return (future_ap_count / future_total) <= 0.10
    
    def get_stats(self):
        """Get current workload statistics."""
        return {
            "total_tasks": self.total_task_count,
            "ap_leo_counts": dict(self.ap_leo_task_count),
            "ap_leo_percentage": {
                name: (count / self.total_task_count * 100) if self.total_task_count > 0 else 0
                for name, count in self.ap_leo_task_count.items()
            }
        }
    
    def log_decision(self, env, task_id, task_type, action_str, target_server, status, reason):
        """
        Log a decision to CSV for analysis (matching FDRL/GREEDY format).
        
        Args:
            env: SimPy environment (for current time)
            task_id: Task ID
            task_type: Task type string
            action_str: Action category (AP_LEO, CLIENT_LEO, FOG_MEO, CLOUD_GEO)
            target_server: Target EdgeServer or None
            status: "ACCEPTED" or "REJECTED"
            reason: Reason string if rejected
        """
        try:
            from src.core import globals
            config = globals.config
            seed = config.get('seed', 'unknown')
            
            log_file = f"results/baseline_decisions_log_seed{seed}.csv"
            file_exists = os.path.isfile(log_file)
            
            os.makedirs("results", exist_ok=True)
            
            with open(log_file, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Time", "Task_ID", "Task_Type", "Action", "Target_Server", "Status", "Reason"])
                
                target_name = target_server.name if target_server else "N/A"
                writer.writerow([
                    f"{env.now:.3f}",
                    task_id,
                    task_type,
                    action_str,
                    target_name,
                    status,
                    reason
                ])
        except Exception as e:
            print(f"[BaselineHeuristic] Failed to log decision: {e}")
    
    def get_action_string(self, current_server, target_server):
        """
        Get action string for logging (matching FDRL format).
        If target_server is None, log the intended layer.
        """
        # If no target was found, log the action we ATTEMPTED to take
        if target_server is None:
            attempted = getattr(self, 'last_attempted_layer', 'LEO')
            if attempted == "MEO":
                return "FOG_MEO"
            if attempted == "GEO":
                return "CLOUD_GEO"
            return "CLIENT_LEO"
        
        # If a target was found, log its actual type
        if target_server.name == current_server.name:
            if target_server.is_acc_point:
                return "AP_LEO"
            return "CLIENT_LEO"
        
        # Remote target
        sat_type = self.satellite_types.get(target_server.name, "LEO")
        if sat_type == "LEO":
            if target_server.is_acc_point:
                return "AP_LEO"
            return "CLIENT_LEO"
        elif sat_type == "MEO":
            return "FOG_MEO"
        elif sat_type == "GEO":
            return "CLOUD_GEO"
        return "UNKNOWN"
