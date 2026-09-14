import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import BinarizedLinear, binarize_activation

class DNNActorCritic(nn.Module):
    """
    Baseline Model based on the DNN (WCNC 2025 Paper).
    Architecture:
    - Actor: FC(State -> 400) -> ReLU -> FC(400 -> 300) -> ReLU -> FC(300 -> Action)
    - Critic: FC(State -> 400) -> ReLU -> FC(400 -> 300) -> ReLU -> FC(300 -> 1)
    All in 32-bit floating point precision.
    """
    def __init__(self, state_dim, action_dim_per_user, num_users):
        super(DNNActorCritic, self).__init__()
        self.num_users = num_users
        self.action_dim_per_user = action_dim_per_user
        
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


class FP32MatchedActorCritic(nn.Module):
    """
    Iso-Architecture Baseline:
    Exact same layer structure as the Proposed BNN (256 -> 256),
    but implemented in full FP32 precision.
    This directly isolates the architectural reduction from the binarization effect,
    providing the required ablation study for Reviewer #2 & #3.
    """
    def __init__(self, state_dim, action_dim_per_user, num_users, hidden_size=256):
        super(FP32MatchedActorCritic, self).__init__()
        self.num_users = num_users
        self.action_dim_per_user = action_dim_per_user
        self.hidden_size = hidden_size

        # Actor
        self.actor_l1 = nn.Linear(state_dim, hidden_size)
        self.actor_l2 = nn.Linear(hidden_size, hidden_size)
        self.actor_l3 = nn.Linear(hidden_size, num_users * action_dim_per_user)

        # Critic
        self.critic_l1 = nn.Linear(state_dim, hidden_size)
        self.critic_l2 = nn.Linear(hidden_size, hidden_size)
        self.critic_l3 = nn.Linear(hidden_size, 1)

        self.htanh = nn.Hardtanh()

    def forward(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.from_numpy(state).float()
        if state.dim() == 1:
            state = state.unsqueeze(0)

        # Actor
        x_a = self.htanh(self.actor_l1(state))
        x_a = self.htanh(self.actor_l2(x_a))
        actor_output = self.actor_l3(x_a)
        action_logits = actor_output.view(-1, self.num_users, self.action_dim_per_user)
        action_probs = F.softmax(action_logits, dim=-1)

        # Critic
        x_c = self.htanh(self.critic_l1(state))
        x_c = self.htanh(self.critic_l2(x_c))
        state_value = self.critic_l3(x_c)

        return action_probs, state_value


class BNNActorCritic(nn.Module):
    """
    Proposed Hybrid BNN Model.
    Architecture:
    - Input & Output Interfaces: Float32 (preserves continuous resolution & probability gradients)
    - Hidden Core: 1-bit Binarized Weights & Activations (XNOR-Popcount operations)
    """
    def __init__(self, state_dim, action_dim_per_user, num_users, hidden_size=256):
        super(BNNActorCritic, self).__init__()
        self.num_users = num_users
        self.action_dim_per_user = action_dim_per_user
        self.hidden_size = hidden_size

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
        if not isinstance(state, torch.Tensor):
            state = torch.from_numpy(state).float()
        if state.dim() == 1:
            state = state.unsqueeze(0)

        # Actor: Hybrid FP32-Bin-FP32
        x_a = self.htanh(self.actor_l1(state))
        x_a = self.htanh(self.actor_l2(x_a)) # Binary Linear
        x_a = binarize_activation(x_a)       # Binary Activation
        actor_output = self.actor_l3(x_a)
        action_logits = actor_output.view(-1, self.num_users, self.action_dim_per_user)
        action_probs = F.softmax(action_logits, dim=-1)

        # Critic
        x_c = self.htanh(self.critic_l1(state))
        x_c = self.htanh(self.critic_l2(x_c))
        x_c = binarize_activation(x_c)
        state_value = self.critic_l3(x_c)

        return action_probs, state_value


def calculate_model_efficiency(state_dim, action_dim_per_user, num_users):
    """
    Calculates exact parameter counts, theoretical memory footprints, and energy
    per inference using standard 45nm CMOS process figures (Horowitz 2014):
    - FP32 MAC: 4.6 pJ (4.6e-6 uJ)
    - FP32 Add: 0.9 pJ (0.9e-6 uJ)
    - 1-bit XNOR + Popcount: 0.1 pJ (0.1e-6 uJ)
    """
    out_dim = num_users * action_dim_per_user

    # 1. Baseline DNN (Actor only, deployed at edge)
    # Layer 1: state_dim x 400 + 400
    # Layer 2: 400 x 300 + 300
    # Layer 3: 300 x out_dim + out_dim
    dnn_fp32_params = (state_dim * 400 + 400) + (400 * 300 + 300) + (300 * out_dim + out_dim)
    dnn_mem_kb = (dnn_fp32_params * 4) / 1024.0
    dnn_flops = 2 * ((state_dim * 400) + (400 * 300) + (300 * out_dim))
    dnn_energy_uj = dnn_flops * 4.6e-6

    # 2. FP32 Matched (Actor only, 256 -> 256)
    fp32_match_params = (state_dim * 256 + 256) + (256 * 256 + 256) + (256 * out_dim + out_dim)
    fp32_match_mem_kb = (fp32_match_params * 4) / 1024.0
    fp32_match_flops = 2 * ((state_dim * 256) + (256 * 256) + (256 * out_dim))
    fp32_match_energy_uj = fp32_match_flops * 4.6e-6

    # 3. Proposed Hybrid BNN (Actor only)
    # Layer 1 (FP32): state_dim x 256 + 256
    # Layer 2 (1-bit weights): 256 x 256 bits, bias 256 FP32
    # Layer 3 (FP32): 256 x out_dim + out_dim
    bnn_fp32_params = (state_dim * 256 + 256) + 256 + (256 * out_dim + out_dim)
    bnn_1bit_params = 256 * 256
    bnn_mem_kb = ((bnn_fp32_params * 4) + (bnn_1bit_params * 0.125)) / 1024.0
    
    # Operations & Energy:
    # Layer 1: FP32 MACs
    # Layer 2: 1-bit XNOR-Popcount ops
    # Layer 3: FP32 MACs
    l1_flops = 2 * state_dim * 256
    l2_ops = 2 * 256 * 256
    l3_flops = 2 * 256 * out_dim
    bnn_energy_uj = (l1_flops * 4.6e-6) + (l2_ops * 0.1e-6) + (l3_flops * 4.6e-6)

    return {
        'DNN': {
            'params': dnn_fp32_params,
            'memory_kb': dnn_mem_kb,
            'energy_uj': dnn_energy_uj,
            'precision': 'FP32 (400x300)'
        },
        'FP32-Matched': {
            'params': fp32_match_params,
            'memory_kb': fp32_match_mem_kb,
            'energy_uj': fp32_match_energy_uj,
            'precision': 'FP32 (256x256)'
        },
        'Proposed BNN': {
            'params': bnn_fp32_params + bnn_1bit_params,
            'memory_kb': bnn_mem_kb,
            'energy_uj': bnn_energy_uj,
            'precision': 'Hybrid 1-bit (256x256)'
        }
    }