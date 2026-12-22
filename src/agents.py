import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from src.models import DNNActorCritic, FP32MatchedActorCritic, BNNActorCritic
from src.utils import BinarizedLinear

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Agent using device: {device}")

class BaseActorCriticAgent:
    """
    Base Actor-Critic Agent with Advantage Actor-Critic (A2C) updates,
    Shannon Entropy regularization, and normalized advantage estimation.
    """
    def __init__(self, model, state_dim, action_dim_per_user, num_users, learning_rate=1e-3, gamma=0.99, entropy_coef=0.01):
        self.state_dim = state_dim
        self.action_dim_per_user = action_dim_per_user
        self.num_users = num_users
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        
        self.model = model.to(device)
        self.actor_params = [p for name, p in self.model.named_parameters() if 'actor' in name]
        self.critic_params = [p for name, p in self.model.named_parameters() if 'critic' in name]
        assert len(self.actor_params) > 0 and len(self.critic_params) > 0, "Failed to partition actor/critic parameters"
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        self.log_probs = []
        self.values = []
        self.entropies = []
        self.rewards = []

    def get_action(self, state, deterministic=False):
        """
        Vectorized action selection across all users.
        """
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)
            
        action_probs, state_value = self.model(state_tensor)
        
        # action_probs shape: (1, num_users, action_dim)
        probs = action_probs[0] # (num_users, action_dim)
        dist = torch.distributions.Categorical(probs)
        
        if deterministic:
            actions = torch.argmax(probs, dim=-1)
            return actions.tolist()
            
        actions = dist.sample() # (num_users,)
        log_prob = dist.log_prob(actions) # (num_users,)
        entropy = dist.entropy() # (num_users,)
        
        self.values.append(state_value)
        self.log_probs.append(log_prob)
        self.entropies.append(entropy)
        
        return actions.tolist()

    def learn(self, next_state, done):
        """
        A2C Update with Generalized Return estimation and Entropy Regularization.
        """
        rewards_tensor = torch.as_tensor(self.rewards, dtype=torch.float32, device=device)
        if rewards_tensor.dim() == 1:
            rewards_tensor = rewards_tensor.unsqueeze(1)
            
        num_users_in_reward = rewards_tensor.shape[1]
        R = torch.zeros(num_users_in_reward, device=device)
        if not done:
            next_state_tensor = torch.as_tensor(next_state, dtype=torch.float32, device=device)
            if next_state_tensor.dim() == 1:
                next_state_tensor = next_state_tensor.unsqueeze(0)
            with torch.no_grad():
                _, next_val = self.model(next_state_tensor)
                R = next_val.squeeze().expand(num_users_in_reward)

        returns = []
        for r in reversed(rewards_tensor):
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.stack(returns, dim=0) # (T, num_users)
        values = torch.cat(self.values, dim=0) # (T, 1)
        if values.shape[1] != returns.shape[1]:
            values = values.expand_as(returns)
            
        log_probs = torch.stack(self.log_probs, dim=0) # (T, num_users)
        entropies = torch.stack(self.entropies, dim=0) # (T, num_users)

        advantages = returns - values
        if advantages.numel() > 1 and advantages.std() > 1e-6:
            norm_advantages = (advantages - advantages.mean(dim=0, keepdim=True)) / (advantages.std(dim=0, keepdim=True) + 1e-8)
        else:
            norm_advantages = advantages

        critic_loss = F.mse_loss(values, returns)
        # Actor loss incorporates policy gradient + entropy bonus for exploration stability
        actor_loss = - (log_probs * norm_advantages.detach()).mean() - self.entropy_coef * entropies.mean()

        total_loss = actor_loss + 0.5 * critic_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_params, max_norm=0.5)
        torch.nn.utils.clip_grad_norm_(self.critic_params, max_norm=0.5)
        self.optimizer.step()

        # Standard BNN latent weight clamping (Courbariaux et al., 2016)
        with torch.no_grad():
            for module in self.model.modules():
                if isinstance(module, BinarizedLinear):
                    module.weight.clamp_(-1.0, 1.0)

        self.log_probs.clear()
        self.values.clear()
        self.entropies.clear()
        self.rewards.clear()

        return total_loss.item()


class DNNAgent(BaseActorCriticAgent):
    """ Baseline Agent (400x300 FP32). """
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=1e-4, gamma=0.99, entropy_coef=0.01):
        model = DNNActorCritic(state_dim, action_dim_per_user, num_users)
        super().__init__(model, state_dim, action_dim_per_user, num_users, learning_rate, gamma, entropy_coef)


class FP32MatchedAgent(BaseActorCriticAgent):
    """ Iso-Architecture Baseline Agent (Shared Per-User 16->128->64 FP32). """
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=5e-4, gamma=0.99, entropy_coef=0.01):
        model = FP32MatchedActorCritic(state_dim, action_dim_per_user, num_users)
        super().__init__(model, state_dim, action_dim_per_user, num_users, learning_rate, gamma, entropy_coef)


class BNNAgent(BaseActorCriticAgent):
    """ Proposed Efficient Hybrid BNN Agent (Shared Per-User 16->128->64, 2x 1-bit Hidden Layers). """
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=5e-4, gamma=0.99, entropy_coef=0.01):
        model = BNNActorCritic(state_dim, action_dim_per_user, num_users)
        super().__init__(model, state_dim, action_dim_per_user, num_users, learning_rate, gamma, entropy_coef)