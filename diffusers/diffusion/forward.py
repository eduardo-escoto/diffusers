# The forwards process progressivly corrups the data by adding parameterized noise.
## We parameterize the Gaussian noise as a markov chain 
## with a parameter for each timestep, beta_t.
## The noise is then of N(x_t, sqrt(1 - beta_t)*x_(t-1), beta_t*I)
## I is the identity matrix.
from torch.nn import Module

def step_forward(t, beta):
    pass 

def forward_process(diffuser: Module):
    pass
