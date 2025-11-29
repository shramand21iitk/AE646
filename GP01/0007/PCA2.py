import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load data
df1 = pd.read_csv('0007/0007_mesh_data_trunc.csv')
df2 = pd.read_csv('0007/0007_walls_mesh_data_trunc.csv')

# Combine data
df = pd.concat([df1[['u', 'v', 'P']], df2[['u', 'v', 'P']]], axis=0).reset_index(drop=True)
df_pts = pd.concat([df1[['X', 'Y', 'Z']], df2[['X', 'Y', 'Z']]], axis=0).reset_index(drop=True)

# Standardize data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# Apply PCA
n_components = 3
pca = PCA(n_components=n_components)
pca_data = pca.fit_transform(scaled_data)

# Create a DataFrame with PCA results
pca_df = pd.DataFrame(data=pca_data, columns=[f'PC{i+1}' for i in range(n_components)])

# Set the last two columns to zero
pca_df[['PC3']] = 0

# Transform back to the scaled original feature space
modified_scaled_data = pca_df.dot(pca.components_) 

# Inverse the scaling to get back to the original feature space
original_space_data = scaler.inverse_transform(modified_scaled_data)

# Create a DataFrame with the result
result_df = pd.DataFrame(data=original_space_data, columns=['u', 'v', 'P'])

# Combine with the original points (X, Y, Z)
final_df = pd.concat([df_pts[['X', 'Y', 'Z']], result_df], axis=1)

# Save to CSV
final_df.to_csv('0007/reconstructed_data2.csv', index=False)

# Print results
print("Modified Data in Original Feature Space:")
print(final_df)