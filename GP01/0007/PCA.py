import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df1 = pd.read_csv('0007/0007_mesh_data_trunc.csv')
df2 = pd.read_csv('0007/0007_walls_mesh_data_trunc.csv')

df = pd.concat([df1[['u', 'v', 'P']], df2[['u', 'v', 'P']]], axis=0).reset_index(drop=True)
df_pts = pd.concat([df1[['X', 'Y', 'Z']], df2[['X', 'Y', 'Z']]], axis=0).reset_index(drop=True)

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

n_components = 3
pca = PCA(n_components=n_components)
pca_data = pca.fit_transform(scaled_data)

pca_df = pd.DataFrame(data=pca_data, columns=[f'PC{i+1}' for i in range(n_components)])

# Print the transformation matrix (principal axes)
#print("Transformation Matrix (Principal Axes):")
#print(pca.components_)
print(np.dot(df, pca.components_))
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)
#print("Original DataFrame:")
#print(df)
print("PCA DataFrame:")
print(pca_df)

#fin_df = pd.concat([df_pts[['X', 'Y', 'Z']], pca_df[['PC1', 'PC2', 'PC3']]], axis=1).reset_index(drop=True)
#fin_df.to_csv('0007/PCA_data.csv')