import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

class NeuralNet(nn.Module):
    def __init__(self, input_size, output_size):
        super(NeuralNet, self).__init__()
        self.linear1 = nn.Linear(input_size, 64)
        self.linear2 = nn.Linear(64, 128)
        self.linear3 = nn.Linear(128, 64)
        self.linear4 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.silu = nn.SiLU()

    def forward(self, x):
        out1 = self.linear1(x)
        out1 = self.silu(out1)
        out2 = self.linear2(out1)
        out2 = self.silu(out2)
        out3 = self.linear3(out2)
        out3 = self.silu(out3)
        u = self.linear4(out3)
        return u

    def compute_derivatives(self, x):
        u = self.forward(x)
        du_dx = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        d2u_dx2 = torch.autograd.grad(du_dx, x, grad_outputs=torch.ones_like(du_dx), create_graph=True)[0]
        return u, du_dx, d2u_dx2

# This block ensures that the training code only runs when the script is executed directly
if __name__ == "__main__":
    input_size = 1
    output_size = 1
    model = NeuralNet(input_size, output_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    num_train_sample = 10000
    L = 2
    A = 1
    E = 3
    c = 3
    n = 2

    x1 = torch.tensor(L*np.random.rand(num_train_sample, 1), dtype=torch.float32, requires_grad=True)
    x2 = torch.tensor(np.zeros((num_train_sample, 1)), dtype=torch.float32, requires_grad=True)
    x3 = torch.tensor(L*np.ones((num_train_sample, 1)), dtype=torch.float32, requires_grad=True)

    num_epochs = 500
    batch_size = 64
    error = np.empty(num_epochs)

    for epoch in range(0, num_epochs):
        for i in range(0, num_train_sample, batch_size):
            optimizer.zero_grad()
            x1_batch = x1[i:i+batch_size]
            x2_batch = x2[i:i+batch_size].clone().detach().requires_grad_(True)
            x3_batch = x3[i:i+batch_size].clone().detach().requires_grad_(True)
            u1, du_dx1, d2u_dx21 = model.compute_derivatives(x1_batch)
            u2, _, _ = model.compute_derivatives(x2_batch)
            _, du_dx3, _ = model.compute_derivatives(x3_batch)
            loss1 = torch.mean((A * E * d2u_dx21 + c * x1_batch) ** 2)
            loss2 = torch.mean(u2 ** 2)
            loss3 = torch.mean(du_dx3**2)
            loss = loss1 + loss2 + loss3
            loss.backward()
            optimizer.step()
        error[epoch] = loss
        if epoch % 100 == 0:
            print(f'epoch {epoch+1}: loss = {loss.item():.8f}')
    
    torch.save(model.state_dict(), 'model.pth')
    plt.figure(figsize=(10, 6))
    plt.plot(range(num_epochs), error, label='Analytical Solution', color='blue')
    plt.xlabel('Epoch iteration')
    plt.ylabel('Loss')
    plt.title('Loss v/s epoch')
    plt.legend()
    plt.grid(True)
    plt.show()