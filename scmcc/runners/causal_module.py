import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalRepresentationModule(nn.Module):
    """
    Learn latent causal representation C ~ q_phi(C|s,a)
    and predict structural reward r_hat = f_psi(C).
    """
    def __init__(self, obs_dim, act_dim, latent_dim=32, hidden_dim=128):
        super().__init__()

        input_dim = obs_dim + act_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, share_obs, joint_actions):
        """
        share_obs: [B, obs_dim]
        joint_actions: [B, act_dim]
        """
        x = torch.cat([share_obs, joint_actions], dim=-1)
        h = self.encoder(x)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        c = self.reparameterize(mu, logvar)
        r_hat = self.reward_head(c)
        return mu, logvar, c, r_hat

    @staticmethod
    def kl_loss(mu, logvar):
        # KL(q(C|s,a) || N(0, I))
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())