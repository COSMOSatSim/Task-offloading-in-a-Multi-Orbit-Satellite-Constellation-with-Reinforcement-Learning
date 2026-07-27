"""
Simple rule-based baseline heuristic for task offloading in satellite networks.

This module implements a static, rule-based heuristic for comparison against
learned approaches like FDRL. No training required.

Rules:
- CPU_Intensive tasks -> GEO satellites
- CPU_and_Data_Intensive tasks -> MEO satellites
- Data intensive (Generic_Service, Batch) -> AP LEO or Client LEO
- AP LEOs capped at 10% of total workload
"""

from .heuristic import BaselineHeuristic

__all__ = ["BaselineHeuristic"]
