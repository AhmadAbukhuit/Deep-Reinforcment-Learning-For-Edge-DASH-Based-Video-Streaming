import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import BinarizedLinear, QuantizedLinearINT8


def _init_fp32_linear(layer, gain=math.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def _init_bnn_linear(layer):
    nn.init.uniform_(layer.weight, -0.5, 0.5)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class DNNActorCritic(nn.Module):
    """
    Centralized FP32 baseline (layer widths 400x300 adopted from Naseh et al., 2025).
    Upgraded with a per-user Critic value head (outputs shape (B, N)) for fair
    credit assignment under unified PPO+GAE training.
    """
    def __init__(self, state_dim, action_dim_per_user, num_users):
        super(DNNActorCritic, self).__init__()
        self.num_users = num_users
        self.action_dim_per_user = action_dim_per_user

        L1, L2 = 400, 300

        self.actor = nn.Sequential(
            nn.Linear(state_dim, L1),
            nn.ReLU(),
            nn.Linear(L1, L2),
            nn.ReLU(),
            nn.Linear(L2, num_users * action_dim_per_user),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, L1),
            nn.ReLU(),
            nn.Linear(L1, L2),
            nn.ReLU(),
            nn.Linear(L2, num_users),
        )

        for seq, head_gain in ((self.actor, 0.01), (self.critic, 1.0)):
            _init_fp32_linear(seq[0], gain=math.sqrt(2.0))
            _init_fp32_linear(seq[2], gain=math.sqrt(2.0))
            _init_fp32_linear(seq[4], gain=head_gain)

    def forward_logits(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.as_tensor(state, dtype=torch.float32)
        if state.dim() == 1:
            state = state.unsqueeze(0)

        actor_output = self.actor(state)
        action_logits = actor_output.view(-1, self.num_users, self.action_dim_per_user)
        state_values = self.critic(state)  # (B, N)
        return action_logits, state_values

    def forward(self, state):
        action_logits, state_values = self.forward_logits(state)
        return F.softmax(action_logits, dim=-1), state_values


class _SharedPerUserActorCritic(nn.Module):
    """
    Base class for the 3-way iso-architecture shared per-user precision ladder:
      Actor:  32 -> 16 [FP32] -> 128 [hidden_cls] -> 64 [hidden_cls] -> 6 [FP32]
      Critic: 32 -> 16 [FP32] -> 128 [hidden_cls] -> 64 [hidden_cls]
              -> concat([x_c, mean_u(x_c)]) (128) -> 1 [FP32] per user
    """
    def __init__(self, state_dim, action_dim_per_user, num_users, hidden_cls,
                 embed_dim=16, hidden1=128, hidden2=64):
        super().__init__()
        if state_dim % num_users != 0:
            raise ValueError(f"state_dim ({state_dim}) must be divisible by num_users ({num_users})")
        self.num_users = num_users
        self.state_dim_per_user = state_dim // num_users
        self.action_dim_per_user = action_dim_per_user
        self.embed_dim = embed_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2

        # Shared per-user Actor
        self.actor_l1 = nn.Linear(self.state_dim_per_user, embed_dim)
        self.actor_l2 = hidden_cls(embed_dim, hidden1)
        self.actor_l3 = hidden_cls(hidden1, hidden2)
        self.actor_l4 = nn.Linear(hidden2, action_dim_per_user)

        # Shared per-user context-conditioned Critic
        self.critic_l1 = nn.Linear(self.state_dim_per_user, embed_dim)
        self.critic_l2 = hidden_cls(embed_dim, hidden1)
        self.critic_l3 = hidden_cls(hidden1, hidden2)
        self.critic_l4 = nn.Linear(hidden2 * 2, 1)

        self.htanh = nn.Hardtanh()

        # Initialization
        _init_fp32_linear(self.actor_l1, gain=math.sqrt(2.0))
        _init_fp32_linear(self.actor_l4, gain=0.01)
        _init_fp32_linear(self.critic_l1, gain=math.sqrt(2.0))
        _init_fp32_linear(self.critic_l4, gain=1.0)
        for layer in (self.actor_l2, self.actor_l3, self.critic_l2, self.critic_l3):
            if isinstance(layer, BinarizedLinear):
                _init_bnn_linear(layer)
            else:
                _init_fp32_linear(layer, gain=math.sqrt(2.0))

    def forward_logits(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.as_tensor(state, dtype=torch.float32)
        if state.dim() == 1:
            state = state.unsqueeze(0)

        batch_size = state.shape[0]
        x = state.view(batch_size, self.num_users, self.state_dim_per_user)

        # Actor
        x_a = self.htanh(self.actor_l1(x))
        x_a = self.htanh(self.actor_l2(x_a))
        x_a = self.htanh(self.actor_l3(x_a))
        action_logits = self.actor_l4(x_a)  # (B, N, A)

        # Context-conditioned per-user Critic
        x_c = self.htanh(self.critic_l1(x))
        x_c = self.htanh(self.critic_l2(x_c))
        x_c = self.htanh(self.critic_l3(x_c))
        global_ctx = x_c.mean(dim=1, keepdim=True).expand_as(x_c)
        critic_in = torch.cat([x_c, global_ctx], dim=-1)  # (B, N, 2*hidden2)
        state_values = self.critic_l4(critic_in).squeeze(-1)  # (B, N)

        return action_logits, state_values

    def forward(self, state):
        action_logits, state_values = self.forward_logits(state)
        return F.softmax(action_logits, dim=-1), state_values


class FP32MatchedActorCritic(_SharedPerUserActorCritic):
    """Iso-architecture shared per-user FP32 baseline."""
    def __init__(self, state_dim, action_dim_per_user, num_users,
                 embed_dim=16, hidden1=128, hidden2=64):
        super().__init__(
            state_dim, action_dim_per_user, num_users,
            hidden_cls=nn.Linear, embed_dim=embed_dim, hidden1=hidden1, hidden2=hidden2
        )


class INT8MatchedActorCritic(_SharedPerUserActorCritic):
    """Iso-architecture shared per-user symmetric INT8 QAT baseline."""
    def __init__(self, state_dim, action_dim_per_user, num_users,
                 embed_dim=16, hidden1=128, hidden2=64):
        super().__init__(
            state_dim, action_dim_per_user, num_users,
            hidden_cls=QuantizedLinearINT8, embed_dim=embed_dim, hidden1=hidden1, hidden2=hidden2
        )


class BNNActorCritic(_SharedPerUserActorCritic):
    """Proposed shared per-user Hybrid 1-bit BNN (FP32 I/O + 2x 1-bit hidden core)."""
    def __init__(self, state_dim, action_dim_per_user, num_users,
                 embed_dim=16, hidden1=128, hidden2=64):
        super().__init__(
            state_dim, action_dim_per_user, num_users,
            hidden_cls=BinarizedLinear, embed_dim=embed_dim, hidden1=hidden1, hidden2=hidden2
        )


def calculate_model_efficiency(state_dim, action_dim_per_user, num_users,
                               embed_dim=16, hidden1=128, hidden2=64):
    """
    Calculates exact deployable Actor parameter counts, memory footprints, and
    compute-only inference energy per control step across `num_users` using
    Horowitz (ISSCC 2014, 45 nm CMOS) arithmetic energy constants:
      - FP32 MAC (32-bit float mult + add):   4.6 pJ (4.6e-6 uJ)
      - INT8 MAC (8-bit mult 0.2 + add 0.1):  0.3 pJ (0.3e-6 uJ)
      - 1-bit XNOR + Popcount op:             0.1 pJ (0.1e-6 uJ)
    """
    if state_dim % num_users != 0:
        raise ValueError(f"state_dim ({state_dim}) must be divisible by num_users ({num_users})")
    state_dim_per_user = state_dim // num_users
    out_dim = num_users * action_dim_per_user

    # 1. Centralized FP32 (layer widths 400x300 from [1])
    dnn_fp32_params = (state_dim * 400 + 400) + (400 * 300 + 300) + (300 * out_dim + out_dim)
    dnn_mem_kb = (dnn_fp32_params * 4) / 1024.0
    dnn_macs = (state_dim * 400) + (400 * 300) + (300 * out_dim)
    dnn_energy_uj = dnn_macs * 4.6e-6

    # Common shared-actor counts
    io_fp32_params = (state_dim_per_user * embed_dim + embed_dim) + (hidden2 * action_dim_per_user + action_dim_per_user)
    hidden_biases = hidden1 + hidden2
    hidden_weights = (embed_dim * hidden1) + (hidden1 * hidden2)
    io_fp32_macs_per_user = (state_dim_per_user * embed_dim) + (hidden2 * action_dim_per_user)

    # 2. FP32-Matched
    fp32_params = io_fp32_params + hidden_biases + hidden_weights
    fp32_mem_kb = (fp32_params * 4) / 1024.0
    fp32_energy_per_user_uj = (io_fp32_macs_per_user + hidden_weights) * 4.6e-6
    fp32_energy_uj = num_users * fp32_energy_per_user_uj

    # 3. INT8-Matched (L1 & L4 FP32, L2 & L3 8-bit weights + FP32 biases)
    int8_fp32_params = io_fp32_params + hidden_biases
    int8_mem_kb = ((int8_fp32_params * 4) + (hidden_weights * 1.0)) / 1024.0
    int8_energy_per_user_uj = (io_fp32_macs_per_user * 4.6e-6) + (hidden_weights * 0.3e-6)
    int8_energy_uj = num_users * int8_energy_per_user_uj

    # 4. Proposed Hybrid BNN (L1 & L4 FP32, L2 & L3 1-bit weights + FP32 biases)
    bnn_fp32_params = io_fp32_params + hidden_biases
    bnn_mem_kb = ((bnn_fp32_params * 4) + (hidden_weights * 0.125)) / 1024.0
    bnn_energy_per_user_uj = (io_fp32_macs_per_user * 4.6e-6) + (hidden_weights * 0.1e-6)
    bnn_energy_uj = num_users * bnn_energy_per_user_uj

    return {
        "Centralized FP32": {
            "params": dnn_fp32_params,
            "fp32_params": dnn_fp32_params,
            "quant_params": 0,
            "bin_params": 0,
            "memory_kb": dnn_mem_kb,
            "energy_uj": dnn_energy_uj,
            "energy_per_user_uj": dnn_energy_uj / num_users,
            "num_users": num_users,
            "precision": "FP32 (400x300, Centralized)",
        },
        "FP32-Matched": {
            "params": fp32_params,
            "fp32_params": fp32_params,
            "quant_params": 0,
            "bin_params": 0,
            "memory_kb": fp32_mem_kb,
            "energy_uj": fp32_energy_uj,
            "energy_per_user_uj": fp32_energy_per_user_uj,
            "num_users": num_users,
            "precision": f"FP32 ({embed_dim}->{hidden1}->{hidden2}, Shared)",
        },
        "INT8-Matched": {
            "params": int8_fp32_params + hidden_weights,
            "fp32_params": int8_fp32_params,
            "quant_params": hidden_weights,
            "bin_params": 0,
            "memory_kb": int8_mem_kb,
            "energy_uj": int8_energy_uj,
            "energy_per_user_uj": int8_energy_per_user_uj,
            "num_users": num_users,
            "precision": f"Hybrid INT8 ({embed_dim}->{hidden1}->{hidden2}, Shared)",
        },
        "Proposed BNN": {
            "params": bnn_fp32_params + hidden_weights,
            "fp32_params": bnn_fp32_params,
            "quant_params": hidden_weights,
            "bin_params": hidden_weights,
            "memory_kb": bnn_mem_kb,
            "energy_uj": bnn_energy_uj,
            "energy_per_user_uj": bnn_energy_per_user_uj,
            "num_users": num_users,
            "precision": f"Hybrid 1-bit ({embed_dim}->{hidden1}->{hidden2}, Shared)",
        },
    }
