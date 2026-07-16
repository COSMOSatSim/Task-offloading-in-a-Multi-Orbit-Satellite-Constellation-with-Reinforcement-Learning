"""
Federated Deep Reinforcement Learning (FDRL) module for task offloading in satellite networks.

This module implements hierarchical FDRL for application-layer task offloading decisions.
The system separates task offloading (what we modify) from network routing (which remains untouched).

FDRL decides WHERE a task should be executed (Self, LEO neighbor, MEO, GEO).
The existing network routing algorithms (BATMAN, GREEDY, ROUND_ROBIN, DSR) handle HOW the task reaches its destination.
"""

from .replay_buffer import ReplayBuffer
from .dqn_model import DQNModel
from .trainer import (LEOTrainer, MEOAggregator, GEOAggregator, FDRLOrchestrator,
                      setup_fdrl_collection, save_fdrl_experiences)
from .inference import FDRLInference

__all__ = [
    'ReplayBuffer',
    'DQNModel', 
    'LEOTrainer',
    'MEOAggregator', 
    'GEOAggregator',
    'FDRLOrchestrator',
    'FDRLInference',
    'setup_fdrl_collection',
    'save_fdrl_experiences'
]