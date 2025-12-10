from torch.nn import Module
from ..util.variance_schedulers import VarianceScheduler


class Diffuser(Module):
    def __init__(self, scheduler: VarianceScheduler):
        super().__init__()
        # Scheduler will handle applying the progressive noise
        self.scheduler = scheduler
