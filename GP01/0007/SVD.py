import pandas as pd
import numpy as np

df1 = pd.read_csv('0007/0007_mesh_data_trunc.csv')
df2 = pd.read_csv('0007/0007_walls_mesh_data_trunc.csv')

q = np.zeros((df1.shape[0] + df2.shape[0], 4))
p = np.zeros((df1.shape[0] + df2.shape[0], 3))

q[:df1.shape[0], 0] = df1['u']
q[:df1.shape[0], 1] = df1['v']
q[:df1.shape[0], 2] = df1['w']
q[:df1.shape[0], 3] = df1['P']
p[:df1.shape[0], 0] = df1['X']
p[:df1.shape[0], 1] = df1['Y']
p[:df1.shape[0], 2] = df1['Z']
q[df1.shape[0]:, 0] = df2['u']
q[df1.shape[0]:, 1] = df2['v']
q[df1.shape[0]:, 2] = df2['w']
q[df1.shape[0]:, 3] = df2['P']
p[df1.shape[0]:, 0] = df2['X']
p[df1.shape[0]:, 1] = df2['Y']
p[df1.shape[0]:, 2] = df2['Z']
#data = np.concatenate((p, q), 1)

