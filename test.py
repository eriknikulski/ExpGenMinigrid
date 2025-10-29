import logging

import gymnasium as gym
from minigrid.wrappers import RGBImgObsWrapper, ImgObsWrapper
from stable_baselines3 import PPO

from config import Config
from train_max_ent import MaxEntEnvironmentWrapper

logger = logging.getLogger(__name__)


def run_model(model, env: gym.Env, n_runs: int = 1):
    for run in range(n_runs):
        obs, info = env.reset()
        terminated = False

        while not terminated:
            env.render()
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)


def main():
    config = Config()
    logger.setLevel(logging.getLevelName(config.logging.level))

    n_runs = 5
    # model_path = 'models/ensemble/model_0.zip'
    model_path = 'models/max_ent.zip'

    env = gym.make(config.environment.id, render_mode='human')
    if config.exp_gen.use_pixel_image:
        env = RGBImgObsWrapper(env, tile_size=config.exp_gen.tile_size)
    env = ImgObsWrapper(env)
    if 'max_ent' in model_path:
        env = MaxEntEnvironmentWrapper(env)

    model = PPO.load(model_path)
    run_model(model, env, n_runs=n_runs)

    env.close()


if __name__ == '__main__':
    main()