import torch
import torch.nn.functional as F
import torch.optim as optim

from src.models import (
    BNNActorCritic,
    DNNActorCritic,
    FP32MatchedActorCritic,
    INT8MatchedActorCritic,
)
from src.utils import BinarizedLinear

# Default to CPU for low-overhead multi-process execution of compact edge MLPs.
DEFAULT_DEVICE = torch.device("cpu")


class BasePPOAgent:
    """
    Unified On-Policy PPO + GAE Agent shared identically across all 4 architectures:
      - Centralized FP32 (400x300 widths from [1])
      - Shared Per-User FP32-Matched
      - Shared Per-User INT8-Matched (symmetric QAT)
      - Shared Per-User Proposed Hybrid BNN (1-bit hidden core)
    """
    def __init__(
        self,
        model,
        state_dim,
        action_dim_per_user,
        num_users,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        ppo_epochs=4,
        minibatches=2,
        entropy_coef=None,
        entropy_coef_start=0.03,
        entropy_coef_end=0.002,
        value_coef=0.5,
        max_grad_norm=0.5,
        reward_scale=0.2,
        device=None,
    ):
        self.state_dim = state_dim
        self.action_dim_per_user = action_dim_per_user
        self.num_users = num_users
        self.base_lr = float(learning_rate)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.ppo_epochs = int(ppo_epochs)
        self.minibatches = int(minibatches)
        if entropy_coef is not None:
            self.entropy_coef_start = float(entropy_coef)
            self.entropy_coef_end = float(entropy_coef)
        else:
            self.entropy_coef_start = float(entropy_coef_start)
            self.entropy_coef_end = float(entropy_coef_end)
        self.value_coef = float(value_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.reward_scale = float(reward_scale)
        self.device = torch.device(device) if device is not None else DEFAULT_DEVICE

        self.model = model.to(self.device)
        self.actor_params = [p for name, p in self.model.named_parameters() if "actor" in name]
        self.critic_params = [p for name, p in self.model.named_parameters() if "critic" in name]
        assert len(self.actor_params) > 0 and len(self.critic_params) > 0, (
            "Failed to partition actor/critic parameters"
        )
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.base_lr)

        # Rollout buffers (no autograd graph kept during rollout collection)
        self.states = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.total_updates = 0

    def get_action(self, state, deterministic=False):
        """Vectorized action selection across all users without tracking gradients."""
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)

        with torch.no_grad():
            action_logits, state_values = self.model.forward_logits(state_tensor)
            logits = action_logits[0]  # (num_users, action_dim)
            vals = state_values[0]     # (num_users,)

            if deterministic:
                actions = torch.argmax(logits, dim=-1)
                return actions.tolist()

            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            log_prob = dist.log_prob(actions)

        self.states.append(state_tensor.squeeze(0).detach())
        self.actions.append(actions.detach())
        self.log_probs.append(log_prob.detach())
        self.values.append(vals.detach())

        return actions.tolist()

    def store_reward(self, user_rewards):
        """Stores per-user rewards (unscaled Eq. (1) QoE; scaled internally by reward_scale)."""
        self.rewards.append([float(r) * self.reward_scale for r in user_rewards])

    def _clear_buffers(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()

    def learn(self, next_state, done, progress=0.0):
        """
        Runs PPO + GAE update over the collected rollout buffer with linear LR
        and entropy annealing.
        """
        T = len(self.rewards)
        if T == 0:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

        progress = max(0.0, min(1.0, float(progress)))
        curr_lr = self.base_lr * max(0.1, 1.0 - 0.9 * progress)
        for pg in self.optimizer.param_groups:
            pg["lr"] = curr_lr
        curr_ent_coef = self.entropy_coef_start + progress * (
            self.entropy_coef_end - self.entropy_coef_start
        )

        states_t = torch.stack(self.states, dim=0)        # (T, state_dim)
        actions_t = torch.stack(self.actions, dim=0)      # (T, N)
        old_log_probs_t = torch.stack(self.log_probs, dim=0)  # (T, N)
        old_values_t = torch.stack(self.values, dim=0)    # (T, N)
        rewards_t = torch.as_tensor(self.rewards, dtype=torch.float32, device=self.device)  # (T, N)
        if rewards_t.dim() == 1:
            rewards_t = rewards_t.unsqueeze(1)

        if done:
            next_val = torch.zeros(self.num_users, dtype=torch.float32, device=self.device)
        else:
            ns_t = torch.as_tensor(next_state, dtype=torch.float32, device=self.device)
            if ns_t.dim() == 1:
                ns_t = ns_t.unsqueeze(0)
            with torch.no_grad():
                _, nv = self.model.forward_logits(ns_t)
                next_val = nv[0]

        # Generalized Advantage Estimation (GAE) per user
        advantages = torch.zeros((T, self.num_users), dtype=torch.float32, device=self.device)
        gae = torch.zeros(self.num_users, dtype=torch.float32, device=self.device)
        for t in reversed(range(T)):
            nv = next_val if t == T - 1 else old_values_t[t + 1]
            delta = rewards_t[t] + self.gamma * nv - old_values_t[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae

        returns = advantages + old_values_t
        adv_std = advantages.std()
        if adv_std > 1e-6:
            norm_adv = (advantages - advantages.mean()) / (adv_std + 1e-8)
        else:
            norm_adv = advantages - advantages.mean()

        # PPO multi-epoch minibatch updates
        mb_count = max(1, min(self.minibatches, T))
        mb_size = max(1, T // mb_count)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        num_steps = 0

        for _ in range(self.ppo_epochs):
            perm = torch.randperm(T, device=self.device)
            for start in range(0, T, mb_size):
                idx = perm[start:start + mb_size]
                if idx.numel() == 0:
                    continue

                logits, values = self.model.forward_logits(states_t[idx])
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions_t[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(torch.clamp(new_log_probs - old_log_probs_t[idx], -20.0, 20.0))
                adv_mb = norm_adv[idx]
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_mb
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = F.mse_loss(values, returns[idx])
                loss = actor_loss + self.value_coef * critic_loss - curr_ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor_params, max_norm=self.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.critic_params, max_norm=self.max_grad_norm)
                self.optimizer.step()

                # Standard BNN latent weight clamping (Hubara / Courbariaux et al., 2016)
                with torch.no_grad():
                    for module in self.model.modules():
                        if isinstance(module, BinarizedLinear):
                            module.weight.clamp_(-1.0, 1.0)

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()
                num_steps += 1
                self.total_updates += 1

        self._clear_buffers()
        denom = max(1, num_steps)
        return {
            "actor_loss": total_actor_loss / denom,
            "critic_loss": total_critic_loss / denom,
            "entropy": total_entropy / denom,
        }


# Backward-compatible alias
BaseActorCriticAgent = BasePPOAgent


class CentralizedFP32Agent(BasePPOAgent):
    """Centralized FP32 PPO baseline (400x300 layer widths from Naseh et al., 2025)."""
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=3e-4, **kwargs):
        model = DNNActorCritic(state_dim, action_dim_per_user, num_users)
        super().__init__(model, state_dim, action_dim_per_user, num_users, learning_rate=learning_rate, **kwargs)


DNNAgent = CentralizedFP32Agent


class FP32MatchedAgent(BasePPOAgent):
    """Iso-architecture shared per-user FP32 PPO baseline."""
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=3e-4, **kwargs):
        model = FP32MatchedActorCritic(state_dim, action_dim_per_user, num_users)
        super().__init__(model, state_dim, action_dim_per_user, num_users, learning_rate=learning_rate, **kwargs)


class INT8MatchedAgent(BasePPOAgent):
    """Iso-architecture shared per-user symmetric INT8 QAT PPO baseline."""
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=3e-4, **kwargs):
        model = INT8MatchedActorCritic(state_dim, action_dim_per_user, num_users)
        super().__init__(model, state_dim, action_dim_per_user, num_users, learning_rate=learning_rate, **kwargs)


class BNNAgent(BasePPOAgent):
    """Proposed shared per-user Hybrid 1-bit BNN PPO agent."""
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=3e-4, **kwargs):
        model = BNNActorCritic(state_dim, action_dim_per_user, num_users)
        super().__init__(model, state_dim, action_dim_per_user, num_users, learning_rate=learning_rate, **kwargs)
