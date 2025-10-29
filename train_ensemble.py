import logging
from typing import Dict, List
import os

import gymnasium as gym
from minigrid.wrappers import ImgObsWrapper, RGBImgObsWrapper
from stable_baselines3 import PPO

from config import Config
from feature_extractor import MinigridFeaturesExtractor


logger = logging.getLogger(__name__)


def train_model(env: gym.Env, policy_kwargs: Dict):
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
    model.learn(config.ensemble.total_timesteps)
    return model


def train_ensemble(env: gym.Env, num_models: int, policy_kwargs: Dict):
    models = []
    logger.info('Starting training ensemble')

    for i in range(num_models):
        logger.info(f'Training model {i}')
        models.append(train_model(env=env, policy_kwargs=policy_kwargs))

    return models


def save_ensemble(models: List):
    config = Config()
    pixel_str = '_pixels' if config.exp_gen.use_pixel_image else ''

    logger.info('Saving ensemble models')
    for i, model in enumerate(models):
        model.save(os.path.join('models', 'ensemble', f'model_{i}{pixel_str}'))


def main():
    config = Config()
    logger.setLevel(logging.getLevelName(config.logging.level))

    policy_kwargs = dict(
        features_extractor_class=MinigridFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=config.ensemble.features_dim),
    )

    env = gym.make(config.environment.id, render_mode='rgb_array')
    if config.exp_gen.use_pixel_image:
        env = RGBImgObsWrapper(env, tile_size=config.exp_gen.tile_size)
    env = ImgObsWrapper(env)

    models = train_ensemble(
        env=env,
        num_models=config.ensemble.num,
        policy_kwargs=policy_kwargs,
    )
    save_ensemble(models)

    env.close()


if __name__ == '__main__':
    main()
