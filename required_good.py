import torch

w = torch.tensor(3.0, requires_grad=True)
y = torch.tensor(3.0)

q = w * y

print(q)