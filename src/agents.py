import torch
import torch.optim as optim

from src.models import PaperBaselineActorCritic, BNNActorCritic

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Agent using device: {device}")

class BaseAgent:
    """ Abstract Base Class for Agents. Defines the interface and common properties."""
    def __init__(self, state_dim, action_dim_per_user, num_users):
        self.state_dim = state_dim
        self.action_dim_per_user = action_dim_per_user
        self.num_users = num_users
    
    def get_action(self, state): raise NotImplementedError
    def learn(self, next_state, done): raise NotImplementedError

class PaperDNNAgent(BaseAgent):
    """
    Baseline Agent matching the WCNC 2025 Paper architecture.
    """
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=1e-4, gamma=0.99):
        super().__init__(state_dim, action_dim_per_user, num_users)
        self.gamma = gamma
        
        # Use the Paper's 400x300 Architecture
        self.model = PaperBaselineActorCritic(state_dim, action_dim_per_user, num_users).to(device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.log_probs = []; self.rewards = []; self.values = []    

    def get_action(self, state):
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
        action_probs, state_value = self.model(state_tensor)
        
        actions_chosen = []
        log_probs_chosen = []
        for user_idx in range(self.num_users):
            m = torch.distributions.Categorical(action_probs[0, user_idx])
            action = m.sample()
            actions_chosen.append(action.item())
            log_probs_chosen.append(m.log_prob(action))
            
        self.values.append(state_value)
        self.log_probs.append(torch.stack(log_probs_chosen)) 
        return actions_chosen 

    def learn(self, next_state, done):
        R = torch.zeros(1, 1).to(device)
        if not done:
            next_state_tensor = torch.from_numpy(next_state).float().unsqueeze(0).to(device)
            _, next_value = self.model(next_state_tensor)
            R = next_value.detach()

        actor_loss = 0; critic_loss = 0
        rewards_tensor = torch.tensor(self.rewards).to(device)

        for i in reversed(range(len(self.rewards))):
            R = self.gamma * R + rewards_tensor[i]
            advantage = R - self.values[i]
            critic_loss += advantage.pow(2)
            actor_loss -= (self.log_probs[i] * advantage.detach()).sum() 
        
        self.optimizer.zero_grad()
        (actor_loss + critic_loss).backward()
        self.optimizer.step()
        self.log_probs = []; self.rewards = []; self.values = []
        return (actor_loss + critic_loss).item() 

class BNNAgent(BaseAgent):
    """
    The Proposed Efficient BNN Agent.
    """
    def __init__(self, state_dim, action_dim_per_user, num_users, learning_rate=1e-3, gamma=0.99):
        super().__init__(state_dim, action_dim_per_user, num_users)
        self.gamma = gamma
        
        # Use the compact 128x128 BNN Architecture
        self.model = BNNActorCritic(state_dim, action_dim_per_user, num_users).to(device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.log_probs = []; self.rewards = []; self.values = []    

    def get_action(self, state):
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
        action_probs, state_value = self.model(state_tensor)
        
        actions_chosen = []
        log_probs_chosen = []
        for user_idx in range(self.num_users):
            m = torch.distributions.Categorical(action_probs[0, user_idx])
            action = m.sample()
            actions_chosen.append(action.item())
            log_probs_chosen.append(m.log_prob(action))
            
        self.values.append(state_value)
        self.log_probs.append(torch.stack(log_probs_chosen))
        return actions_chosen

    def learn(self, next_state, done):
        R = torch.zeros(1, 1).to(device)
        if not done:
            next_state_tensor = torch.from_numpy(next_state).float().unsqueeze(0).to(device)
            _, next_value = self.model(next_state_tensor)
            R = next_value.detach()

        actor_loss = 0; critic_loss = 0
        rewards_tensor = torch.tensor(self.rewards).to(device)

        for i in reversed(range(len(self.rewards))):
            R = self.gamma * R + rewards_tensor[i]
            advantage = R - self.values[i]
            critic_loss += advantage.pow(2)
            actor_loss -= (self.log_probs[i] * advantage.detach()).sum() 
        
        self.optimizer.zero_grad()
        (actor_loss + critic_loss).backward()
        # Gradient Clipping for BNN stability
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
        self.optimizer.step()
        self.log_probs = []; self.rewards = []; self.values = []
        return (actor_loss + critic_loss).item()