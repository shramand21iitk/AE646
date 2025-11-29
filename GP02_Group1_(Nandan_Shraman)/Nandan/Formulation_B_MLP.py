import torch
import torch.nn as nn
import torch.optim as optim
import os 
import numpy as np

# Define the neural network for the PINN
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        # 5-layer fully connected network with 50 neurons per layer
        self.hidden_layers = nn.Sequential(
            nn.Linear(1, 5),  #  ( n)
            nn.Tanh(),
            nn.Linear(5, 10),
            nn.Tanh(),
            nn.Linear(10,5),
            nn.Tanh(),
            nn.Linear(5, 1)  # output is u (velocity in x-direction)
        )

    def forward(self, n):
        inputs = n  # concatenate x and y coordinates
        f = self.hidden_layers(inputs)  # predict u(x, y)
        return f


def equation_residual(model, n, m):
    f = model(n)


    f_n = torch.autograd.grad(f, n, grad_outputs=torch.ones_like(f), create_graph=True)[0]
    f_nn = torch.autograd.grad(f_n, n, grad_outputs=torch.ones_like(f_n), create_graph=True)[0]
    f_nnn = torch.autograd.grad(f_nn, n, grad_outputs=torch.ones_like(f_nn), create_graph=True)[0]

    residual = f_nnn + 0.5*(m+1)*f*f_nn + (m)*(1 - f_n**2)
    return residual

def lower_bc(model, n):
    f= model(n)
    
    f_n = torch.autograd.grad(f, n, grad_outputs=torch.ones_like(f), create_graph=True)[0]
    
    return torch.mean((f)**2 +(f_n)**2)

def upper_bc(model, n):
    f= model(n)
    f_n = torch.autograd.grad(f, n, grad_outputs=torch.ones_like(f), create_graph=True)[0]
    
    return torch.mean((f_n-1)**2)


def solve(m,number_of_points,optimiser,epochs,lambda_pde,lambda_bc_0,lambda_bc_1, learn_rate,name ):
    num = int(number_of_points)
    model = PINN()
    if optimiser == "adam":
        optimizer = optim.Adam(model.parameters(), learn_rate)
        
    
    ## GRID
    
    low = 0
    high = 5
    n = torch.linspace(0, high, num, requires_grad=True)
    n= n.reshape(-1, 1)
    n_low = torch.tensor(0, dtype=torch.float32,requires_grad=True).reshape(-1, 1)
    n_up  = torch.tensor(high, dtype=torch.float32,requires_grad=True).reshape(-1, 1)
    
    ## LOSSES
    
    total = []
    bc_0 =  []
    bc_1 = []
    pde =  []
    
    
    
    for epoch in range(epochs):
        optimizer.zero_grad()

        pde_loss = torch.mean(equation_residual(model, n,m) ** 2)
        pde.append(pde_loss.detach().numpy())

        bc_0_loss = lower_bc(model, n_low)
        bc_1_loss = upper_bc(model,n_up)
        bc_0.append(bc_0_loss.detach().numpy())
        bc_1.append(bc_1_loss.detach().numpy())

        loss = (lambda_pde*pde_loss + lambda_bc_0*bc_0_loss + lambda_bc_1*bc_1_loss)/(lambda_pde+ lambda_bc_1+lambda_bc_0)

        loss.backward()

        optimizer.step()
        if epoch % 1000 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}')
    path ='./' + name + 'model.pth'
    torch.save(model, path)
    return model, np.array(pde), np.array(bc_0), np.array(bc_1),lambda_pde*np.array(pde) + lambda_bc_0*np.array(bc_0) + lambda_bc_1*np.array(bc_0)
    