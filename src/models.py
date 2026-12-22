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
    Iso-Architecture Baseline (Shared Per-User FP32):
    Exact same layer structure as the Proposed Hybrid BNN:
    [Per-User State (32) -> 16 -> 128 -> 64 -> Action (6)],
    but implemented entirely in full FP32 precision.
    """
    def __init__(self, state_dim, action_dim_per_user, num_users, embed_dim=16, hidden1=128, hidden2=64):
        super(FP32MatchedActorCritic, self).__init__()
        if state_dim % num_users != 0:
            raise ValueError(f"state_dim ({state_dim}) must be divisible by num_users ({num_users})")
        self.num_users = num_users
        self.state_dim_per_user = state_dim // num_users
        self.action_dim_per_user = action_dim_per_user
        self.embed_dim = embed_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2

        # Shared per-user Actor (FP32)
        self.actor_l1 = nn.Linear(self.state_dim_per_user, embed_dim)
        self.actor_l2 = nn.Linear(embed_dim, hidden1)
        self.actor_l3 = nn.Linear(hidden1, hidden2)
        self.actor_l4 = nn.Linear(hidden2, action_dim_per_user)

        # Shared per-user Critic with mean-pooling across users (FP32)
        self.critic_l1 = nn.Linear(self.state_dim_per_user, embed_dim)
        self.critic_l2 = nn.Linear(embed_dim, hidden1)
        self.critic_l3 = nn.Linear(hidden1, hidden2)
        self.critic_l4 = nn.Linear(hidden2, 1)

        self.htanh = nn.Hardtanh()

    def forward(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.from_numpy(state).float()
        if state.dim() == 1:
            state = state.unsqueeze(0)

        batch_size = state.shape[0]
        x = state.view(batch_size, self.num_users, self.state_dim_per_user)

        # Actor
        x_a = self.htanh(self.actor_l1(x))
        x_a = self.htanh(self.actor_l2(x_a))
        x_a = self.htanh(self.actor_l3(x_a))
        action_logits = self.actor_l4(x_a)
        action_probs = F.softmax(action_logits, dim=-1)

        # Critic
        x_c = self.htanh(self.critic_l1(x))
        x_c = self.htanh(self.critic_l2(x_c))
        x_c = self.htanh(self.critic_l3(x_c))
        state_value = self.critic_l4(x_c.mean(dim=1))

        return action_probs, state_value


class BNNActorCritic(nn.Module):
    """
    Proposed Shared Per-User Hybrid BNN Model.
    Architecture: [FP32 Input (32 -> 16) -> 128 (1-bit Bin) -> 64 (1-bit Bin) -> FP32 Output (6)]
    - Input & Output Interfaces: Float32 (preserves continuous resolution & probability gradients)
    - Hidden Core (2 layers): 1-bit Binarized Weights & Activations (XNOR-Popcount operations)
    """
    def __init__(self, state_dim, action_dim_per_user, num_users, embed_dim=16, hidden1=128, hidden2=64):
        super(BNNActorCritic, self).__init__()
        if state_dim % num_users != 0:
            raise ValueError(f"state_dim ({state_dim}) must be divisible by num_users ({num_users})")
        self.num_users = num_users
        self.state_dim_per_user = state_dim // num_users
        self.action_dim_per_user = action_dim_per_user
        self.embed_dim = embed_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2

        # Shared per-user Actor: Hybrid FP32 - Bin - Bin - FP32
        self.actor_l1 = nn.Linear(self.state_dim_per_user, embed_dim)
        self.actor_l2 = BinarizedLinear(embed_dim, hidden1)
        self.actor_l3 = BinarizedLinear(hidden1, hidden2)
        self.actor_l4 = nn.Linear(hidden2, action_dim_per_user)

        # Shared per-user Critic with mean-pooling across users: Hybrid FP32 - Bin - Bin - FP32
        self.critic_l1 = nn.Linear(self.state_dim_per_user, embed_dim)
        self.critic_l2 = BinarizedLinear(embed_dim, hidden1)
        self.critic_l3 = BinarizedLinear(hidden1, hidden2)
        self.critic_l4 = nn.Linear(hidden2, 1)

        self.htanh = nn.Hardtanh()

    def forward(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.from_numpy(state).float()
        if state.dim() == 1:
            state = state.unsqueeze(0)

        batch_size = state.shape[0]
        x = state.view(batch_size, self.num_users, self.state_dim_per_user)

        # Actor
        x_a = self.htanh(self.actor_l1(x))
        x_a = self.htanh(self.actor_l2(x_a))
        x_a = self.htanh(self.actor_l3(x_a))
        action_logits = self.actor_l4(x_a)
        action_probs = F.softmax(action_logits, dim=-1)

        # Critic
        x_c = self.htanh(self.critic_l1(x))
        x_c = self.htanh(self.critic_l2(x_c))
        x_c = self.htanh(self.critic_l3(x_c))
        state_value = self.critic_l4(x_c.mean(dim=1))

        return action_probs, state_value


def calculate_model_efficiency(state_dim, action_dim_per_user, num_users, embed_dim=16, hidden1=128, hidden2=64):
    """
    Calculates exact deployable actor parameter counts, memory footprints, and inference energy
    per step across `num_users` using standard 45nm CMOS process figures (Horowitz 2014):
    - FP32 MAC (multiply-accumulate): 4.6 pJ (4.6e-6 uJ)
    - 1-bit XNOR + Popcount op:       0.1 pJ (0.1e-6 uJ)
    """
    if state_dim % num_users != 0:
        raise ValueError(f"state_dim ({state_dim}) must be divisible by num_users ({num_users})")
    state_dim_per_user = state_dim // num_users
    out_dim = num_users * action_dim_per_user

    # 1. Baseline DNN (centralized actor, 1 forward pass for all num_users)
    dnn_fp32_params = (state_dim * 400 + 400) + (400 * 300 + 300) + (300 * out_dim + out_dim)
    dnn_mem_kb = (dnn_fp32_params * 4) / 1024.0
    dnn_macs = (state_dim * 400) + (400 * 300) + (300 * out_dim)
    dnn_energy_uj = dnn_macs * 4.6e-6

    # 2. FP32-Matched (shared per-user weights, executed across num_users per step)
    fp32_match_params = (
        (state_dim_per_user * embed_dim + embed_dim)
        + (embed_dim * hidden1 + hidden1)
        + (hidden1 * hidden2 + hidden2)
        + (hidden2 * action_dim_per_user + action_dim_per_user)
    )
    fp32_match_mem_kb = (fp32_match_params * 4) / 1024.0
    fp32_match_macs_per_user = (
        (state_dim_per_user * embed_dim)
        + (embed_dim * hidden1)
        + (hidden1 * hidden2)
        + (hidden2 * action_dim_per_user)
    )
    fp32_match_energy_per_user_uj = fp32_match_macs_per_user * 4.6e-6
    fp32_match_energy_uj = num_users * fp32_match_energy_per_user_uj

    # 3. Proposed Hybrid BNN (shared per-user weights: L1 & L4 FP32, L2 & L3 1-bit weights + FP32 biases)
    bnn_fp32_params = (
        (state_dim_per_user * embed_dim + embed_dim)
        + hidden1
        + hidden2
        + (hidden2 * action_dim_per_user + action_dim_per_user)
    )
    bnn_1bit_params = (embed_dim * hidden1) + (hidden1 * hidden2)
    bnn_mem_kb = ((bnn_fp32_params * 4) + (bnn_1bit_params * 0.125)) / 1024.0

    bnn_fp32_macs_per_user = (state_dim_per_user * embed_dim) + (hidden2 * action_dim_per_user)
    bnn_1bit_ops_per_user = (embed_dim * hidden1) + (hidden1 * hidden2)
    bnn_energy_per_user_uj = (bnn_fp32_macs_per_user * 4.6e-6) + (bnn_1bit_ops_per_user * 0.1e-6)
    bnn_energy_uj = num_users * bnn_energy_per_user_uj

    return {
        'DNN': {
            'params': dnn_fp32_params,
            'fp32_params': dnn_fp32_params,
            'bin_params': 0,
            'memory_kb': dnn_mem_kb,
            'energy_uj': dnn_energy_uj,
            'energy_per_user_uj': dnn_energy_uj / num_users,
            'num_users': num_users,
            'precision': 'FP32 (400x300, Centralized)'
        },
        'FP32-Matched': {
            'params': fp32_match_params,
            'fp32_params': fp32_match_params,
            'bin_params': 0,
            'memory_kb': fp32_match_mem_kb,
            'energy_uj': fp32_match_energy_uj,
            'energy_per_user_uj': fp32_match_energy_per_user_uj,
            'num_users': num_users,
            'precision': f'FP32 ({embed_dim}->{hidden1}->{hidden2}, Shared)'
        },
        'Proposed BNN': {
            'params': bnn_fp32_params + bnn_1bit_params,
            'fp32_params': bnn_fp32_params,
            'bin_params': bnn_1bit_params,
            'memory_kb': bnn_mem_kb,
            'energy_uj': bnn_energy_uj,
            'energy_per_user_uj': bnn_energy_per_user_uj,
            'num_users': num_users,
            'precision': f'Hybrid 1-bit ({embed_dim}->{hidden1}->{hidden2}, Shared)'
        }
    }