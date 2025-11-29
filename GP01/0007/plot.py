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

plotter = pv.Plotter()
plotter.add_mesh(mesh1, scalars='p', cmap='viridis', scalar_bar_args={'title': 'Pressure Field'})
plotter.add_mesh(mesh2, scalars='p', cmap='viridis', opacity=0.5)
plotter.view_xy()
plotter.show()

plotter = pv.Plotter()
plotter.add_mesh(mesh1, scalars='p', cmap='viridis', scalar_bar_args={'title': 'Velocity Field'})
plotter.add_mesh(mesh2, scalars='p', cmap='viridis', opacity=0.5)
plotter.add_arrows(mesh1.points, mesh1.point_data['U'], mag=1.0, color='white')
plotter.add_arrows(mesh2.points, mesh2.point_data['U'], mag=1.0, color='red')
plotter.view_xy()
plotter.show()