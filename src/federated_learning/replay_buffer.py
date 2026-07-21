"""
Experience replay buffer for DQN training.
Stores (state, action, reward, next_state, done) tuples.
"""

import os
import pickle
import random
from collections import deque

import numpy as np


class ReplayBuffer:
    """
    Fixed-size buffer for storing experience tuples.
    Supports prioritized experience replay (optional).
    """
    
    def __init__(self, capacity=10000, seed=None):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            seed: Random seed for sampling reproducibility
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def push(self, state, action, reward, next_state, done):
        """
        Add a new experience to the buffer.
        
        Args:
            state: State vector (numpy array)
            action: Action index (int)
            reward: Reward value (float)
            next_state: Next state vector (numpy array)
            done: Whether episode ended (bool)
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        """
        Randomly sample a batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            List of (state, action, reward, next_state, done) tuples
        """
        if len(self.buffer) < batch_size:
            return random.sample(self.buffer, len(self.buffer))
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)
    
    def save(self, filepath):
        """Save buffer contents to file."""
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(list(self.buffer), f)
    
    def load(self, filepath):
        """Load buffer contents from file."""
        with open(filepath, "rb") as f:
            self.buffer = deque(pickle.load(f), maxlen=self.capacity)
    
    def clear(self):
        """Clear all experiences from the buffer."""
        self.buffer.clear()
    
    def get_all(self):
        """Get all experiences as a list."""
        return list(self.buffer)