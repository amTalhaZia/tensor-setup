import torch

# Input fixed
x = torch.tensor(2.0)

# Learnable number
w = torch.tensor(3.0, requires_grad=True)

# Correct answer
y = torch.tensor(10.0)

# Learning rate
lr = 0.1

# 1. Forward pass
y_pred = w * x
loss = (y_pred - y) ** 2  

# 2. Backward pass (Calculates gradients)
loss.backward()  

print("--- Before Update ---")
print("w:", w.item())  
print("loss:", loss.item())  
# grad = 2 * (y_pred- y)x
print("gradient:", w.grad.item())  

# 3. Update the weight manually
with torch.no_grad():
    w -= lr * w.grad

# 4. Zero out the gradients for the next round
w.grad.zero_()  # Fixed typo: 'grad_zero()' -> 'grad.zero_()'

print("\n--- After Update ---")
print("w:", w.item())
print("gradient:", w.grad.item()) # This will now be 0.0 