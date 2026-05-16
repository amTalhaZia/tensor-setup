import torch

x = torch.tensor(3.0)
w = torch.tensor(3.0, requires_grad=True)

y_pred = w * x
y_true = torch.tensor(10.0)

loss = (y_pred - y_true) ** 2

loss.backward()

print("prediction", y_pred.item())
print("Loss", loss.item())
print("w.grad", w.grad.item())

# new_value = old_value - (learn_rate * gradient) 
y = w * x
print(y)



