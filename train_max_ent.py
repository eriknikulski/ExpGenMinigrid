import logging
import os
from typing import Dict, SupportsFloat, Any

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, WrapperObsType, Wrapper
from minigrid.wrappers import ImgObsWrapper, RGBImgObsWrapper
from stable_baselines3 import PPO

from config import Config
from feature_extractor import MinigridFeaturesExtractor


logger = logging.getLogger(__name__)


class MaxEntEnvironmentWrapper(Wrapper):
    def __init__(self, env):
        """A wrapper that changes the internal reward calculation to use a max entropy approach,
         as described in the paper: Explore to Generalize in Zero-Shot RL (https://arxiv.org/abs/2306.03072)

        Args:
            env: The environment to apply the wrapper
        """
        super().__init__(env)
        self.config = Config()
        # preallocate space for observation_trajectory this avoids extending a list and converting it to numpy
        self.observations_trajectory = np.zeros([self.config.exp_gen.horizon, *self.observation_space.shape])
        # using the index allows to hold only the past 'horizon' observations in the trajectory
        self.obs_insertion_index = 0
        # necessary for the first runs to avoid using prefilled zeros for the calculation
        self.obs_insertion_index_overflow = False

    def step(
        self, action: ActType
    ) -> tuple[WrapperObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)

        self._add_observation_to_trajectory(observation)

        internal_reward = self._compute_internal_reward(observation)

        # TODO: use more meaningful normalization
        # TODO: also does it make sense to consider the feature space?
        internal_reward = np.clip(internal_reward / 300, 0, 1)  # 300 is a (kind of arbitrary) magic number

        return observation, internal_reward, terminated, truncated, info

    def _add_observation_to_trajectory(self, observation: WrapperObsType):
        # insert observation to trajectory
        self.observations_trajectory[self.obs_insertion_index] = observation
        # increase insertion index
        self.obs_insertion_index += 1
        # handle index overflow
        if self.obs_insertion_index >= self.observations_trajectory.shape[0]:
            self.obs_insertion_index = 0
            self.obs_insertion_index_overflow = True

    def _get_valid_trajectory(self) -> np.ndarray:
        """Return only the filled part of the trajectory buffer."""
        if self.obs_insertion_index_overflow:
            return self.observations_trajectory
        return self.observations_trajectory[:self.obs_insertion_index]

    def _compute_internal_reward(self, observation: np.ndarray) -> float:
        """Compute novelty reward based on distance to past observations."""
        trajectory = self._get_valid_trajectory()
        if len(trajectory) == 0:
            return 0.0

        diff = np.expand_dims(observation, axis=0) - trajectory
        norms = np.linalg.norm(diff.reshape(diff.shape[0], -1),
                               ord=self.config.max_ent.p_norm, axis=-1)

        k = self.config.max_ent.neighborhood_size - 1
        return np.partition(norms, k)[k] if len(norms) > k else float(np.max(norms))

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[WrapperObsType, dict[str, Any]]:
        self.obs_insertion_index = 0
        self.obs_insertion_index_overflow = False
        self.observations_trajectory = np.zeros([self.config.exp_gen.horizon, *self.observation_space.shape])
        return self.env.reset(seed=seed, options=options)


def train_max_ent(env: gym.Env, policy_kwargs: Dict):
    config = Config()

    verbose = int(logger.level in (logging.DEBUG, logging.INFO))
    tensorboard_log = config.logging.get('tensorboard_log') if config.logging.use_tensorboard else None

    model = PPO(
        'CnnPolicy',
        env=env,
        policy_kwargs=policy_kwargs,
        verbose=verbose,
        tensorboard_log=tensorboard_log,
    )
    model.learn(config.max_ent.total_timesteps, tb_log_name='PPO_MaxEnt')
    return model


def save_max_ent(model):
    config = Config()
    pixel_str = '_pixels' if config.exp_gen.use_pixel_image else ''

    logger.info('Saving Max Entropy Model')
    model.save(os.path.join('models', f'max_ent{pixel_str}'))


def main():
    config = Config()
    logger.setLevel(logging.getLevelName(config.logging.level))

    policy_kwargs = dict(
        features_extractor_class=MinigridFeaturesExtractor,
        features_extractor_kwargs=dict(
            features_dim=config.ensemble.features_dim,
            recurrent=config.max_ent.recurrent,
            recurrent_hidden_size=config.max_ent.recurrent_hidden_size,
        ),
    )

    env = gym.make(config.environment.id, render_mode='rgb_array')
    if config.exp_gen.use_pixel_image:
        env = RGBImgObsWrapper(env, tile_size=config.exp_gen.tile_size)
    env = ImgObsWrapper(env)
    env = MaxEntEnvironmentWrapper(env)

    model = train_max_ent(env=env, policy_kwargs=policy_kwargs)
    save_max_ent(model)

    env.close()


if __name__ == '__main__':
    main()
