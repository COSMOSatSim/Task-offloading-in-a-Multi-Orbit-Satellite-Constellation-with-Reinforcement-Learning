"""
Deep Q-Network model for task offloading decisions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random


class DQNModel(nn.Module):
    """
    Simple feedforward DQN for task offloading.
    Input: State vector (25 dimensions)
    Output: Q-values for each action (4 actions: Self, LEO, MEO, GEO)
    """
    
    def __init__(self, input_size=25, hidden_size=64, num_actions=4):
        """
        Initialize DQN model.
        
        Args:
            input_size: Number of state features
            hidden_size: Size of hidden layers
            num_actions: Number of possible actions (4)
        """
        super(DQNModel, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_actions = num_actions
        
        # Network layers
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_actions)
        
        # Activation
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Forward pass: state -> Q-values
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            
        Returns:
            Tensor of shape (batch_size, num_actions) with Q-values
        """
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values
    
    def get_action(self, state, epsilon=0.0, action_space=None):
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: State vector (numpy array or torch.Tensor)
            epsilon: Exploration rate (0-1)
            action_space: List of valid actions (default: [0,1,2,3])
            
        Returns:
            action: Selected action index
        """
        if action_space is None:
            action_space = list(range(self.num_actions))
        
        if random.random() < epsilon:
            # Random exploration
            return random.choice(action_space)
        else:
            # Exploitation: select action with highest Q-value
            if isinstance(state, np.ndarray):
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
            else:
                state_tensor = state.unsqueeze(0) if state.dim() == 1 else state
            
            with torch.no_grad():
                q_values = self.forward(state_tensor).squeeze(0)
                # Mask invalid actions
                mask = torch.zeros_like(q_values)
                for a in action_space:
                    mask[a] = 1.0
                q_values = q_values * mask
                return torch.argmax(q_values).item()
    
    def get_q_values(self, state):
        """
        Get Q-values for a given state.
        
        Args:
            state: State vector (numpy array or torch.Tensor)
            
        Returns:
            q_values: Tensor of shape (num_actions,) with Q-values
        """
        if isinstance(state, np.ndarray):
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
        else:
            state_tensor = state.unsqueeze(0) if state.dim() == 1 else state
            
        with torch.no_grad():
            q_values = self.forward(state_tensor).squeeze(0)
        return q_values
    
    def save_model(self, filepath):
        """Save model weights to file."""
        torch.save(self.state_dict(), filepath)
    
    def load_model(self, filepath):
        """Load model weights from file."""
        self.load_state_dict(torch.load(filepath))
        self.eval()