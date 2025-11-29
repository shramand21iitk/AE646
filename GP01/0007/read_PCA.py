import pandas as pd
import pyvista as pv
import numpy as np

df = pd.read_csv('0007/reconstructed_data.csv')

points = df[['X', 'Y', 'Z']].to_numpy()
point_cloud = pv.PolyData(points)
point_cloud['u'] = df['u'].to_numpy()

plotter = pv.Plotter()
plotter.add_mesh(point_cloud, scalars='u', point_size=10, render_points_as_spheres=True)
plotter.show()