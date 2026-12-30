"""Learned observation encoder, action-specific linear maps and reward readout."""
import torch
from torch import nn
from torch.nn import functional as F


class StateEncoder(nn.Sequential):
    def __init__(self, latent_dim=3, hidden_dim=32):
        super().__init__(nn.Linear(12, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim),
                         nn.SiLU(), nn.Linear(hidden_dim, latent_dim), nn.Tanh())


class ActionMatrices(nn.Module):
    def __init__(self, latent_dim, variant="matrices"):
        super().__init__()
        count = 1 if variant == "shared" else 4
        value = torch.eye(latent_dim).repeat(count, 1, 1) + .01 * torch.randn(count, latent_dim, latent_dim)
        self.matrices = nn.Parameter(value, requires_grad=variant != "frozen")
        self.shared = variant == "shared"

    def forward(self, latent, actions):
        index = torch.zeros_like(actions) if self.shared else actions
        return torch.bmm(self.matrices[index], latent.unsqueeze(-1)).squeeze(-1)


class NonlinearTransition(nn.Module):
    """Explicit MLP ablation; never used in the default AGRP model."""
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(latent_dim + 4, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim))

    def forward(self, latent, actions):
        return self.network(torch.cat((latent, F.one_hot(actions, 4).to(latent.dtype)), dim=-1))


class RewardEstimator(nn.Module):
    def __init__(self, latent_dim, hidden_dim=32, action_conditioned=False):
        super().__init__()
        self.action_conditioned = action_conditioned
        inputs = 2 * latent_dim + 4 if action_conditioned else latent_dim
        self.network = nn.Sequential(nn.Linear(inputs, hidden_dim), nn.SiLU(),
                                     nn.Linear(hidden_dim, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, previous, actions, predicted):
        inputs = (torch.cat((previous, F.one_hot(actions, 4).to(previous.dtype), predicted), dim=-1)
                  if self.action_conditioned else predicted)
        return self.network(inputs).squeeze(-1)


class AGRPModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = StateEncoder(config.latent_dim, config.hidden_dim)
        self.transition = (NonlinearTransition(config.latent_dim, config.hidden_dim) if config.transition == "mlp"
                           else ActionMatrices(config.latent_dim, config.transition))
        self.reward = RewardEstimator(config.latent_dim, config.hidden_dim, config.reward_model == "action_conditioned")

    def losses(self, observation, action, reward, next_observation):
        latent = self.encoder(observation)
        with torch.no_grad():
            target = self.encoder(next_observation)
        predicted = self.transition(latent, action)
        estimate = self.reward(latent, action, predicted)
        dynamics_loss = F.l1_loss(predicted, target, reduction="mean")
        reward_loss = F.smooth_l1_loss(estimate, reward)
        regularization = (self.transition.matrices.square().mean()
                          if isinstance(self.transition, ActionMatrices) else latent.new_zeros(()))
        std = torch.sqrt(latent.var(dim=0, unbiased=False) + 1e-6)
        variance_loss = torch.relu(self.config.variance_floor - std).mean()
        total = (self.config.dynamics_weight * dynamics_loss + self.config.reward_weight * reward_loss
                 + self.config.matrix_regularization * regularization + self.config.variance_weight * variance_loss)
        metrics = {"loss": total.detach(), "dynamics_loss": dynamics_loss.detach(),
                   "reward_loss": reward_loss.detach(), "latent_variance": latent.detach().var(0, unbiased=False).mean(),
                   "latent_norm": latent.detach().norm(dim=-1).mean(), "predicted_norm": predicted.detach().norm(dim=-1).mean(),
                   "reward_mae": (estimate.detach() - reward).abs().mean(), "variance_loss": variance_loss.detach()}
        if isinstance(self.transition, ActionMatrices):
            singular = torch.linalg.svdvals(self.transition.matrices.detach())
            metrics.update(matrix_sv_min=singular.min(), matrix_sv_max=singular.max())
        return total, metrics
