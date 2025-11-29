import pyvista as pv
import pandas as pd

# Read the VTK files
mesh1 = pv.read('0007/0007/0007.vtk')
mesh2 = pv.read('0007/0007/0007_walls.vtk')

# Extract the points, pressure, and velocity data from mesh1
points1 = mesh1.points  # X, Y, Z coordinates
pressure1 = mesh1.point_data['p']  # Pressure data
velocity1 = mesh1.point_data['U']  # Velocity data (3 components: Ux, Uy, Uz)

# Extract the points, pressure, and velocity data from mesh2
points2 = mesh2.points  # X, Y, Z coordinates
pressure2 = mesh2.point_data['p']  # Pressure data
velocity2 = mesh2.point_data['U']  # Velocity data (3 components: Ux, Uy, Uz)

# Combine the data into pandas DataFrames
df1 = pd.DataFrame(points1, columns=['X', 'Y', 'Z'])
df1['Pressure'] = pressure1
df1[['Velocity_X', 'Velocity_Y', 'Velocity_Z']] = velocity1

df2 = pd.DataFrame(points2, columns=['X', 'Y', 'Z'])
df2['Pressure'] = pressure2
df2[['Velocity_X', 'Velocity_Y', 'Velocity_Z']] = velocity2

# Save the DataFrames to CSV files
df1.to_csv('0007/0007_mesh_data.csv', index=False)
df2.to_csv('0007/0007_walls_mesh_data.csv', index=False)