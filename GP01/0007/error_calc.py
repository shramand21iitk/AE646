import pandas as pd
import numpy as np

df1 = pd.read_csv('0007/0007_mesh_data_trunc.csv')
df2 = pd.read_csv('0007/0007_walls_mesh_data_trunc.csv')
df = pd.concat([df1[['u', 'v', 'P']], df2[['u', 'v', 'P']]], axis=0).reset_index(drop=True)
df_recon1 = pd.read_csv('0007/reconstructed_data.csv')
df_recon2 = pd.read_csv('0007/reconstructed_data2.csv')

u = df['u'].to_numpy()
v = df['v'].to_numpy()
P = df['P'].to_numpy()
u1 = df_recon1['u'].to_numpy()
v1 = df_recon1['v'].to_numpy()
P1 = df_recon1['P'].to_numpy()
u2 = df_recon2['u'].to_numpy()
v2 = df_recon2['v'].to_numpy()
P2 = df_recon2['P'].to_numpy()

error1 = np.sum(((u-u1)**2)**0.5) + np.sum(((v-v1)**2)**0.5) + np.sum(((P-P1)**2)**0.5)
error2 = np.sum(((u-u2)**2)**0.5) + np.sum(((v-v2)**2)**0.5) + np.sum(((P-P2)**2)**0.5)

print(error1)
print(error2)
