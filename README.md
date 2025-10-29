Partial implementation of the paper: "Explore to Generalize in Zero-Shot RL" by Zisselman et al.; for Minigrid environments.

Paper: https://arxiv.org/abs/2306.03072

## Current limitations
- only trained on one environment (one MDP)
- MaxEntropy model doesn't use a GRU
- not trained on pixels
- only uses a normal CNN architecture and not Impala