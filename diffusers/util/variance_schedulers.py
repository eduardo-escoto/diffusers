from torch import normal, rand

from typing import Literal, Callable

NOISE_TYPES = Literal["Gaussian", "Uniform"]

class VarianceScheduler:
    """
    Main thing here is probably figuring out: Are betas pre-determined? Randomized initially? Hyperparameters?
    """
    def __init__(self, noise_type: NOISE_TYPES, time_steps: int):
        self.time_steps = time_steps
        self.noise_type = noise_type
        
        # Diffusion should start at t = 0
        self.t = 0

    """
    Take in noise_type and return the torch generator for randomization
    """
    @staticmethod
    def get_random_gen(noise_type: NOISE_TYPES) -> Callable:
        match noise_type:
            case "Gaussian":
                return normal
            case "Uniform":
                return rand
            case _: 
                raise ValueError("Not a valid noise type! (baka)")

    """
    Should get the current time-step, apply the noise with the appropriate beta_t parameter, and with the proper random generator.
    """
    def step_forward(self):
        pass
    