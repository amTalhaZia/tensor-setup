import torch
import torch.nn as nn 

w = torch.tensor(0., requires_grad=True)


class MyModel(nn.Module):


    def __init__(self):
        super().__init__()

