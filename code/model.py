import torch
import torch.nn as nn
import torch.nn.functional as F
from bnn_utils import BinarizedLinear, binarize_activation

class PaperBaselineActorCritic(nn.Module):
    """
    Baseline Model based on the WCNC 2025 Paper.
    Architecture:
    - Actor: FC(State -> 400) -> ReLU -> FC(400 -> 300) -> ReLU -> FC(300 -> Action)
    - Critic: FC(State -> 400) -> ReLU -> FC(400 -> 300) -> ReLU -> FC(300 -> 1)
    """
    def __init__(self, state_dim, action_dim_per_user, num_users):
        super(PaperBaselineActorCritic, self).__init__()
        self.num_users = num_users
        self.action_dim_per_user = action_dim_per_user
        
        # Paper specified dimensions
        L1 = 400
        L2 = 300

        # Actor Network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, L1),
            nn.ReLU(),
            nn.Linear(L1, L2),
            nn.ReLU(),
            nn.Linear(L2, num_users * action_dim_per_user)
        )

        # Critic Network
        self.critic = nn.Sequential(
            nn.Linear(state_dim, L1),
            nn.ReLU(),
            nn.Linear(L1, L2),
            nn.ReLU(),
            nn.Linear(L2, 1)
        )

    def forward(self, state):
        if not isinstance(state, torch.Tensor): 
            state = torch.from_numpy(state).float()
        if state.dim() == 1: 
            state = state.unsqueeze(0)

        # Actor
        actor_output = self.actor(state)
        action_logits = actor_output.view(-1, self.num_users, self.action_dim_per_user)
        action_probs = F.softmax(action_logits, dim=-1)

        # Critic
        state_value = self.critic(state)

        return action_probs, state_value


class BNNActorCritic(nn.Module):
    """
    Your Proposed BNN Model.
    Architecture: Compact (128 -> 128) with Binary Weights.
    """
    def __init__(self, state_dim, action_dim_per_user, num_users, base_hidden_size=128):
        super(BNNActorCritic, self).__init__()
        self.num_users = num_users
        self.action_dim_per_user = action_dim_per_user
        
        # Compact size
        hidden_size = 256 

        # Actor
        self.actor_l1 = nn.Linear(state_dim, hidden_size)
        self.actor_l2 = BinarizedLinear(hidden_size, hidden_size)
        self.actor_l3 = nn.Linear(hidden_size, num_users * action_dim_per_user)

        # Critic
        self.critic_l1 = nn.Linear(state_dim, hidden_size)
        self.critic_l2 = BinarizedLinear(hidden_size, hidden_size)
        self.critic_l3 = nn.Linear(hidden_size, 1)
        
        self.htanh = nn.Hardtanh()

    def forward(self, state):
        if not isinstance(state, torch.Tensor): state = torch.from_numpy(state).float()
        if state.dim() == 1: state = state.unsqueeze(0)

        # Actor
        x_a = self.htanh(self.actor_l1(state))
        x_a = self.htanh(self.actor_l2(x_a)) # Binary Layer
        x_a = binarize_activation(x_a)       # Binary Activation
        actor_output = self.actor_l3(x_a)
        action_probs = F.softmax(actor_output.view(-1, self.num_users, self.action_dim_per_user), dim=-1)

        # Critic
        x_c = self.htanh(self.critic_l1(state))
        x_c = self.htanh(self.critic_l2(x_c))
        x_c = binarize_activation(x_c)
        state_value = self.critic_l3(x_c)

        return action_probs, state_value