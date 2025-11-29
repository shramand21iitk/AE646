import torch
import numpy as np
import matplotlib.pyplot as plt
from PINN2 import NeuralNet

# Load the trained model
input_size = 1
output_size = 1
model = NeuralNet(input_size, output_size)
model.load_state_dict(torch.load('model.pth'))
model.eval()

# Define constants
L = 2
A = 1
E = 3
c = 3
n = 2

# Generate x values
x = np.arange(0, L, 0.01)

# Compute the analytical solution for u(x)
u_analytical = (c/(6*A*E))*(3*L*L*x - x*x*x)

# Convert x to a torch tensor and compute the model's predictions
x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(1)

with torch.no_grad():  # Disable gradient calculation for evaluation
    u_predicted = model(x_tensor).numpy()

# Plot the analytical and predicted u(x)
plt.figure(figsize=(10, 6))
plt.plot(x, u_analytical, label='Analytical Solution', color='blue')
plt.plot(x, u_predicted, label='Predicted Solution (Model)', color='red', linestyle='--')
plt.xlabel('x')
plt.ylabel('u(x)')
plt.title('Comparison of Analytical and Predicted u(x)')
plt.legend()
plt.grid(True)
plt.show()
