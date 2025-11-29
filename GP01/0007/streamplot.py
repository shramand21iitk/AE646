import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the data from the CSV file
df = pd.read_csv('0007/reconstructed_data.csv')

# Drop the 'P' and 'Z' columns if they exist
if 'P' in df.columns:
    df.drop('P', axis=1, inplace=True)
if 'Z' in df.columns:
    df.drop('Z', axis=1, inplace=True)

# Convert the DataFrame to a NumPy array
data = df.to_numpy()

# Assuming the first two rows are X and Y coordinates and the next two are u and v
x = data[0]  # X coordinates
y = data[1]  # Y coordinates
u = data[2]  # U (horizontal) component
v = data[3]  # V (vertical) component

# Sort by X
sorted_indices_x = np.argsort(x)
x_sorted = x[sorted_indices_x]
y_sorted = y[sorted_indices_x]
u_sorted = u[sorted_indices_x]
v_sorted = v[sorted_indices_x]

# Now sort each group of (Y, u, v) by Y where X is constant
# Assuming X and Y are 1D arrays; for multi-dimensional cases, further modifications are needed

# Group by each unique X and sort Y, u, v within each group
x_final = []
y_final = []
u_final = []
v_final = []

# Iterate over each unique X value
for unique_x in np.unique(x_sorted):
    mask = x_sorted == unique_x
    
    y_group = y_sorted[mask]
    u_group = u_sorted[mask]
    v_group = v_sorted[mask]
    
    sorted_indices_y = np.argsort(y_group)
    
    x_final.append(np.full_like(y_group, unique_x))  # Keep X constant for the group
    y_final.append(y_group[sorted_indices_y])
    u_final.append(u_group[sorted_indices_y])
    v_final.append(v_group[sorted_indices_y])

# Convert lists to arrays
x_final = np.concatenate(x_final)
y_final = np.concatenate(y_final)
u_final = np.concatenate(u_final)
v_final = np.concatenate(v_final)

# Generate a grid for x and y coordinates using meshgrid
X, Y = np.meshgrid(np.unique(x_final), np.unique(y_final))
'''
# Reshape u and v to match the grid
u_grid = np.reshape(u_final, X.shape)
v_grid = np.reshape(v_final, X.shape)
'''
# Create the streamplot
plt.figure(figsize=(8, 6))
plt.streamplot(X, Y, u_final, v_final, density=1, linewidth=1, arrowsize=1)
plt.title('Streamplot of the Vector Field (X and Y Sorted)')
plt.xlabel('X')
plt.ylabel('Y')
plt.tight_layout()
plt.show()
