import torch
import torch.nn as nn
import numpy as np

class NeuralNet(nn.Module):
    def __init__(self, input_size, output_size):
        super(NeuralNet, self).__init__()
        self.linear1 = nn.Linear(input_size, 64)
        self.linear2 = nn.Linear(64, 128)
        self.linear3 = nn.Linear(128, 64)
        self.linear4 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
    def forward(self, x):
        out1 = self.linear1(x)
        out1 = self.relu(out1)
        out2 = self.linear2(out1)
        out2 = self.relu(out2)
        out3 = self.linear3(out2)
        out3 = self.relu(out3)
        u = self.linear4(out3)
        return u
    def compute_derivatives(self, x):
        u = self.forward(x)
        du_dx = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        d2u_dx2 = torch.autograd.grad(du_dx, x, grad_outputs=torch.ones_like(du_dx), create_graph=True)[0]
        return u, du_dx, d2u_dx2

input_size = 1
output_size = 1
model = NeuralNet(input_size, output_size)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_train_sample = 5000
L = 2
A = 1
E = 3
c = 3
n = 2
x1 = torch.tensor(2*L*np.random.rand(num_train_sample, 1), dtype=torch.float32, requires_grad=True)
x2 = torch.tensor(np.zeros((num_train_sample, 1)), dtype=torch.float32, requires_grad=True)
x3 = torch.tensor(2*L*np.ones((num_train_sample, 1)), dtype=torch.float32, requires_grad=True)

# Training loop for PINN
for i in range(num_train_sample):
    optimizer.zero_grad()
    u2, _, _ = model.compute_derivatives(x2[i].view(1, -1))
    _, du_dx3, _ = model.compute_derivatives(x3[i].view(1, -1))
    u1, du_dx1, d2u_dx21 = model.compute_derivatives(x1[i].view(1, -1))
    loss1 = (A * E * d2u_dx21 + c * x1[i].view(1, -1)) ** 2
    loss2 = u2 ** 2
    loss3 = (E * du_dx3 * n + (c * (L ** 2)) / A) ** 2
    loss = loss1 + loss2 + loss3
    loss.backward()
    optimizer.step()
    if i % 100 == 0:
        print(f'epoch {i+1}: loss = {loss.item():.8f}')
