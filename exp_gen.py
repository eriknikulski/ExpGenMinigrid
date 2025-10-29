from collections import Counter
import logging
import os

import gymnasium as gym
from minigrid.wrappers import ImgObsWrapper, RGBImgObsWrapper
import numpy
from stable_baselines3 import PPO

from config import Config


logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)

logger = logging.getLogger(__name__)


def exp_gen(ensemble, max_ent, env: gym.Env):
    config = Config()
    consensus_threshold = config.exp_gen.consensus_threshold

    def _consensus(actions):
        counter = Counter([action.item() for action in actions])
        try:
            most_common = counter.most_common()[0]
            return most_common[0] if most_common[1] >= consensus_threshold else None
        except IndexError:
            logger.warning('No actions found')
            return None

    alpha = config.exp_gen.alpha
    horizon = config.exp_gen.horizon

    exploration_steps = 0
    observations = []
    _log = []

    observation, info = env.reset()
    observations.append(observation)
    _log.append({
        'observation': observation,
        'reward': 0,
        'terminated': False,
        'truncated': False,
        'info': info,
    })

    logger.info(f'Starting exp_gen...')
    steps = 0
    env.reset()
    terminated = False

    while not terminated and steps < horizon:
        proposed_actions = [model.predict(observations[-1])[0] for model in ensemble]
        exploration_steps -= 1
        if _consensus(proposed_actions) and exploration_steps < 1:
            action = _consensus(proposed_actions)
            logger.info('Ensemble found a consensus')
        else:
            action, _ = max_ent.predict(observation)   # TODO: isn't the observation history required here?
            exploration_steps = numpy.random.geometric(alpha)
            logger.info(f'Exploration step')

        observation, reward, terminated, truncated, info = env.step(action)
        observations.append(observation)
        _log.append({
            'observation': observation,
            'reward': reward,
            'terminated': terminated,
            'truncated': truncated,
            'info': info,
        })
        steps += 1

    return _log


def load_ensemble():
    config = Config()

    models = []

    logger.info('Loading ensemble...')
    for file in os.listdir(os.path.join('models', 'ensemble')):
        if ((config.exp_gen.use_pixel_image and 'pixels' not in file) or
            (not config.exp_gen.use_pixel_image and 'pixels' in file)):
            continue
        file_path = os.path.join('models', 'ensemble', file)
        if not os.path.isfile(file_path):
            continue
        models.append(PPO.load(file_path))

    return models


def load_max_ent():
    config = Config()
    pixel_str = '_pixels' if config.exp_gen.use_pixel_image else ''

    logger.info('Loading max_ent model...')
    return PPO.load(os.path.join('models', f'max_ent{pixel_str}'))


def main():
    config = Config()
    logger.setLevel(logging.getLevelName(config.logging.level))

    ensemble = load_ensemble()
    max_ent = load_max_ent()

    env = gym.make(config.environment.id, render_mode='human')
    if config.exp_gen.use_pixel_image:
        env = RGBImgObsWrapper(env, tile_size=config.exp_gen.tile_size)
    env = ImgObsWrapper(env)

    for _ in range(config.exp_gen.n_runs):
        exp_gen(ensemble, max_ent, env)

    env.close()


if __name__ == '__main__':
    main()
