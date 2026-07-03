"""
Multi-Tier Round Robin routing algorithm for satellite edge computing simulation.

This module implements a round-robin based routing strategy that works within the 
existing routing framework. When satellites forward tasks to neighbors, this algorithm
selects the next neighbor using round-robin across different tiers (LEO, MEO, GEO).

The algorithm respects the physical constraint that only LEO satellites can be access points
(receive tasks directly from ground). MEO and GEO satellites receive tasks via routing from
LEO satellites.

For CPU-intensive tasks, it prefers higher tiers (GEO > MEO > LEO) for offloading.
"""

from src.classes.StaticSatellite import get_satellite_type
from src.core import globals

config = globals.config


class MultiTierRoundRobin:
    """
    Multi-tier round-robin routing for neighbor selection.
    
    When a satellite needs to forward a task to a neighbor, this algorithm
    selects the next neighbor using round-robin, while preferring higher tiers
    (GEO > MEO > LEO) for CPU-intensive tasks.
    """
    
    def __init__(self):
        """Initialize the multi-tier round-robin router."""
        # Track round-robin indices for neighbor selection
        # We track per-satellite to ensure each satellite cycles through its neighbors fairly
        self.neighbor_indices = {}  # {server_name: current_index}
    
    def classify_neighbor(self, neighbor_server):
        """
        Classify a single neighbor server by its orbital tier.
        
        Args:
            neighbor_server: EdgeServer object
            
        Returns:
            str: "LEO", "MEO", "GEO", or "UNKNOWN"
        """
        return get_satellite_type(neighbor_server.satellite)
    
    def get_tier_priority(self, sat_type):
        """
        Get priority value for a satellite tier (higher = more preferred).
        For CPU-intensive tasks, we prefer GEO > MEO > LEO.
        
        Args:
            sat_type: Satellite type ("LEO", "MEO", "GEO")
            
        Returns:
            int: Priority value
        """
        priority = {"GEO": 3, "MEO": 2, "LEO": 1, "UNKNOWN": 0}
        return priority.get(sat_type, 0)
    
    def sort_neighbors_by_tier(self, neighbors, task_type):
        """
        Sort neighbors by tier preference for a given task type.
        For CPU-intensive tasks: GEO > MEO > LEO
        For other tasks: same order (higher tiers preferred)
        
        Args:
            neighbors: dict of {neighbor_server: hop_count} or list of neighbor servers
            task_type: Task type string
            
        Returns:
            list: Sorted list of neighbor servers
        """
        if isinstance(neighbors, dict):
            neighbor_list = list(neighbors.keys())
        else:
            neighbor_list = list(neighbors)
        
        # Sort by tier priority (higher tiers first for CPU tasks)
        def sort_key(neighbor):
            tier = self.classify_neighbor(neighbor)
            return -self.get_tier_priority(tier)  # Negative for descending sort
        
        return sorted(neighbor_list, key=sort_key)
    
    def select_next_neighbor_round_robin(self, current_server, neighbors, task):
        """
        Select the next neighbor using round-robin across all tiers.
        
        This is the main method used when a satellite needs to forward a task.
        It cycles through ALL valid neighbors in a round-robin fashion, grouped by tier.
        For CPU-intensive tasks, it orders neighbors as GEO > MEO > LEO, then cycles
        through them all in sequence.
        
        Args:
            current_server: The server that wants to forward a task
            neighbors: dict of {neighbor_server: hop_count} or list of neighbors
            task: Task object (to check visited satellites and get task_type)
            
        Returns:
            EdgeServer or None: Selected neighbor server, or None if no valid neighbors
        """
        if not neighbors:
            return None
        
        # Convert to list if it's a dict
        if isinstance(neighbors, dict):
            neighbor_list = list(neighbors.keys())
        else:
            neighbor_list = list(neighbors)
        
        # Filter out already visited satellites to avoid loops
        valid_neighbors = [n for n in neighbor_list if n.name not in task.visited]
        
        if not valid_neighbors:
            return None
        
        # Sort ALL neighbors by tier preference (GEO first, then MEO, then LEO)
        tier_sorted_neighbors = self.sort_neighbors_by_tier(valid_neighbors, task.task_type)
        
        server_name = current_server.name
        
        # Get current round-robin index for this server
        current_index = self.neighbor_indices.get(server_name, 0)
        
        # Select next neighbor in round-robin order from the tier-sorted list
        selected_index = current_index % len(tier_sorted_neighbors)
        selected_neighbor = tier_sorted_neighbors[selected_index]
        
        # Update index for next time
        self.neighbor_indices[server_name] = (current_index + 1) % len(tier_sorted_neighbors)
        
        return selected_neighbor


# Global instance
multi_tier_rr_router = MultiTierRoundRobin()


def select_neighbor_round_robin(current_server, neighbors, task):
    """
    Public interface for round-robin neighbor selection.
    
    Args:
        current_server: EdgeServer that wants to forward a task
        neighbors: dict or list of neighbor servers
        task: Task object
        
    Returns:
        EdgeServer or None: Selected neighbor
    """
    return multi_tier_rr_router.select_next_neighbor_round_robin(current_server, neighbors, task)