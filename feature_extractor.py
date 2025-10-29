import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
import torch.nn as nn


class MinigridFeaturesExtractor(BaseFeaturesExtractor):
    """
    https://minigrid.farama.org/content/training/
    """

    def __init__(
            self,
            observation_space: gym.Space,
            features_dim: int = 512,
            recurrent: bool = False,
            recurrent_hidden_size: int = 512,
            normalized_image: bool = False,
    ) -> None:
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 16, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(16, 32, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (2, 2)),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            hidden_size = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

        # TODO: doesn't work since the hidden state is not maintained over the sequence
        self.gru = None
        if recurrent:
            self.gru = nn.GRU(hidden_size, recurrent_hidden_size, batch_first=True)
            hidden_size = recurrent_hidden_size

        self.linear = nn.Sequential(nn.Linear(hidden_size, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        out = self.cnn(observations)

        if self.gru is not None:
            out = out.unsqueeze(0)  # Add seq_len dimension = 1
            out, _ = self.gru(out)  # TODO: doesn't work since the hidden state is not maintained over the sequence
            out = out.squeeze(0)  # Remove seq_len dimension

        return self.linear(out)
