"""
Multi-Tier Round Robin routing algorithm for satellite edge computing simulation.

This module implements a round-robin based routing strategy that distributes tasks
across satellites in different tiers (LEO, MEO, GEO) based on task requirements.

For CPU-intensive tasks, it prefers higher tiers (GEO > MEO > LEO).
Within each tier, tasks are distributed using round-robin for fair load balancing.
"""

from src.classes.StaticSatellite import get_satellite_type
from src.core import globals

config = globals.config


class MultiTierRoundRobin:
    """
    Multi-tier round-robin routing algorithm.
    
    Maintains separate round-robin indices for each tier and task type combination.
    Preferentially routes CPU-intensive tasks to higher tiers (GEO, MEO).
    """
    
    def __init__(self):
        """Initialize the multi-tier round-robin router."""
        # Track round-robin indices for each tier
        self.rr_indices = {
            "LEO": 0,
            "MEO": 0,
            "GEO": 0
        }
        
        # Separate indices for different task types if needed
        self.rr_indices_by_task = {}
        
    def classify_servers_by_tier(self, servers):
        """
        Classify a list of servers by their orbital tier.
        
        Args:
            servers: List of EdgeServer objects
            
        Returns:
            dict: {tier_name: [list_of_servers_in_tier]}
        """
        tiered_servers = {"LEO": [], "MEO": [], "GEO": []}
        
        for server in servers:
            sat_type = get_satellite_type(server.satellite)
            if sat_type in tiered_servers:
                tiered_servers[sat_type].append(server)
            else:
                # Unknown types go to LEO by default
                tiered_servers["LEO"].append(server)
        
        return tiered_servers
    
    def get_preferred_tier(self, task_type):
        """
        Determine the preferred tier for a given task type.
        
        Args:
            task_type: String task type ("CPU_Intensive", "CPU_and_Data_Intensive", etc.)
            
        Returns:
            list: Ordered list of preferred tiers (highest priority first)
        """
        # For CPU-intensive tasks, prefer higher tiers
        if task_type in ("CPU_Intensive", "CPU_and_Data_Intensive"):
            return ["GEO", "MEO", "LEO"]  # Higher tiers first
        else:
            # For other tasks, prefer any tier but start with GEO/MEO for load balancing
            return ["GEO", "MEO", "LEO"]
    
    def select_server_round_robin(self, tiered_servers, task_type):
        """
        Select a server using round-robin within the preferred tier.
        
        Args:
            tiered_servers: dict {tier_name: [list_of_servers]}
            task_type: String task type
            
        Returns:
            EdgeServer or None: Selected server, or None if no servers available
        """
        preferred_tiers = self.get_preferred_tier(task_type)
        
        for tier in preferred_tiers:
            servers_in_tier = tiered_servers.get(tier, [])
            
            if servers_in_tier:
                # Get current round-robin index for this tier
                current_index = self.rr_indices.get(tier, 0)
                
                # Select server at current index
                selected_index = current_index % len(servers_in_tier)
                selected_server = servers_in_tier[selected_index]
                
                # Update round-robin index for this tier
                self.rr_indices[tier] = (current_index + 1) % len(servers_in_tier)
                
                return selected_server
        
        # If no servers found in any preferred tier, return None
        return None
    
    def select_server_with_filtering(self, tiered_servers, task_type, d_cpu, d_net, D_r, 
                                    energy_budget_max, file_size_bytes=None, bandwidth_Bps=None):
        """
        Select a server using round-robin with basic filtering (deadline, energy).
        For CPU-intensive tasks, cycles through all tiers (GEO -> MEO -> LEO) in round-robin fashion.
        
        Args:
            tiered_servers: dict {tier_name: [list_of_servers]}
            task_type: String task type
            d_cpu: CPU demand in seconds
            d_net: Network demand in seconds  
            D_r: Original deadline
            energy_budget_max: Maximum energy budget
            file_size_bytes: Optional file size for energy calculation
            bandwidth_Bps: Optional bandwidth for energy calculation
            
        Returns:
            EdgeServer or None: Selected server, or None if no suitable servers found
        """
        from src.classes.StaticSatellite import get_satellite_type
        
        preferred_tiers = self.get_preferred_tier(task_type)
        
        # For CPU-intensive tasks, we want to cycle through all tiers
        # Maintain a global round-robin across all tiers for fair distribution
        all_suitable_servers = []
        
        for tier in preferred_tiers:
            servers_in_tier = tiered_servers.get(tier, [])
            
            if not servers_in_tier:
                continue
                
            # Get deadline multiplier for this tier
            deadline_multiplier = 1.0
            if tier == "MEO":
                deadline_multiplier = config.get("deadline_multiplier_MEO", 2.0)
            elif tier == "GEO":
                deadline_multiplier = config.get("deadline_multiplier_GEO", 3.0)
            
            effective_D_r = D_r * deadline_multiplier
            
            # Add all suitable servers from this tier
            for server in servers_in_tier:
                if self._can_handle_task(server, task_type, d_cpu, d_net, effective_D_r, 
                                       energy_budget_max, file_size_bytes, bandwidth_Bps):
                    all_suitable_servers.append(server)
        
        if not all_suitable_servers:
            return None
        
        # Use round-robin across ALL suitable servers from all tiers
        current_index = self.rr_indices.get("ALL", 0)
        selected_index = current_index % len(all_suitable_servers)
        selected_server = all_suitable_servers[selected_index]
        
        # Update global round-robin index
        self.rr_indices["ALL"] = (current_index + 1) % len(all_suitable_servers)
        
        return selected_server
    
    def _can_handle_task(self, server, task_type, d_cpu, d_net, effective_D_r, 
                       energy_budget_max, file_size_bytes=None, bandwidth_Bps=None):
        """
        Check if a server can handle a task within constraints.
        
        Args:
            server: EdgeServer to check
            task_type: Task type
            d_cpu: CPU demand
            d_net: Network demand
            effective_D_r: Effective deadline for this tier
            energy_budget_max: Maximum energy budget
            file_size_bytes: Optional file size
            bandwidth_Bps: Optional bandwidth
            
        Returns:
            bool: True if server can handle the task
        """
        # Calculate predicted response time
        Wc = server.W_cpu()
        Wn = server.W_net()
        R_predicted = Wc + d_cpu + Wn + d_net
        
        # Estimate energy requirements
        C_sen = getattr(server, "C_sen", 1e9)
        eps_cpu = server.compute_execution_energy(d_cpu, C_sen)
        
        if file_size_bytes is not None and bandwidth_Bps is not None:
            eps_net = server.compute_routing_energy(file_size_bytes, bandwidth_Bps)
        else:
            eps_net = 0.0
        
        # Check constraints
        if R_predicted > effective_D_r:
            return False
        if (eps_cpu + eps_net) > server.energy:
            return False
        
        return True


# Global instance for use throughout the simulation
multi_tier_rr = MultiTierRoundRobin()


def select_server_multi_tier_rr(servers, task_type, d_cpu, d_net, D_r, 
                               energy_budget_max, file_size_bytes=None, bandwidth_Bps=None):
    """
    Public interface for multi-tier round-robin server selection.
    
    Args:
        servers: List of available EdgeServer objects
        task_type: String task type
        d_cpu: CPU demand in seconds
        d_net: Network demand in seconds
        D_r: Original deadline
        energy_budget_max: Maximum energy budget
        file_size_bytes: Optional file size
        bandwidth_Bps: Optional bandwidth
        
    Returns:
        EdgeServer or None: Selected server
    """
    # Classify servers by tier
    tiered_servers = multi_tier_rr.classify_servers_by_tier(servers)
    
    # Select using round-robin with filtering
    return multi_tier_rr.select_server_with_filtering(
        tiered_servers, task_type, d_cpu, d_net, D_r,
        energy_budget_max, file_size_bytes, bandwidth_Bps
    )