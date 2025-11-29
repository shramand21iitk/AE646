import pandas as pd
import numpy as np

# Load data
df1 = pd.read_csv('0007/0007_mesh_data.csv')
df2 = pd.read_csv('0007/0007_walls_mesh_data.csv')

# Convert relevant columns to numpy arrays
p1 = df1['Pressure'].to_numpy()
ux1 = df1['Velocity_X'].to_numpy()
uy1 = df1['Velocity_Y'].to_numpy()
uz1 = df1['Velocity_Z'].to_numpy()
x1 = df1['X'].to_numpy()
y1 = df1['Y'].to_numpy()
z1 = df1['Z'].to_numpy()

p2 = df2['Pressure'].to_numpy()
ux2 = df2['Velocity_X'].to_numpy()
uy2 = df2['Velocity_Y'].to_numpy()
uz2 = df2['Velocity_Z'].to_numpy()
x2 = df2['X'].to_numpy()
y2 = df2['Y'].to_numpy()
z2 = df2['Z'].to_numpy()

# Apply boolean indexing to remove unwanted points
mask1 = ~(z1 == 1) & (x1 > -5) & (x1 < 5) & (y1 > -5) & (y1 < 5)
mask2 = ~(z2 == 1)

# Filter arrays using the mask
x1, y1, z1 = x1[mask1], y1[mask1], z1[mask1]
ux1, uy1, uz1, p1 = ux1[mask1], uy1[mask1], uz1[mask1], p1[mask1]

x2, y2, z2 = x2[mask2], y2[mask2], z2[mask2]
ux2, uy2, uz2, p2 = ux2[mask2], uy2[mask2], uz2[mask2], p2[mask2]

# Create dictionaries and dataframes
dict1 = {'X': x1, 'Y': y1, 'Z': z1, 'u': ux1, 'v': uy1, 'w': uz1, 'P': p1}
dict2 = {'X': x2, 'Y': y2, 'Z': z2, 'u': ux2, 'v': uy2, 'w': uz2, 'P': p2}
df3 = pd.DataFrame(dict1)
df4 = pd.DataFrame(dict2)

# Save the filtered data to CSV files
df3.to_csv('0007/0007_mesh_data_trunc.csv', index=False)
df4.to_csv('0007/0007_walls_mesh_data_trunc.csv', index=False)
