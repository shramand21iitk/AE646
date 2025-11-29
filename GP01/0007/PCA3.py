import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load data
df1 = pd.read_csv('0007/0007_mesh_data_trunc.csv')
df2 = pd.read_csv('0007/0007_walls_mesh_data_trunc.csv')
df = pd.concat([df1[['u', 'v', 'P']], df2[['u', 'v', 'P']]], axis=0).reset_index(drop=True)

data_matrix = df.to_numpy()
'''
# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
'''
# Reshape the scaled data to the desired shape for PCA
reshaped_data = data_matrix.reshape(1433, 732)

# Initialize the PCA model with the same number of components as columns
pca = PCA(n_components=732)
pca_data = pca.fit_transform(reshaped_data)
error = np.zeros(732)


# Loop through and set specific columns to zero, then transform back
for i in range(0, 732):
    columns_to_zero = np.arange(731, 731-i, -1)
    modified_pca_data = np.copy(pca_data)  # Copy pca_data to avoid modifying it directly
    modified_pca_data[:, columns_to_zero] = 0
    
    # Transform back to the scaled original feature space
    recovered_scaled_data = pca.inverse_transform(modified_pca_data)
    
    # Reshape back to the original shape
    recovered_data = recovered_scaled_data.reshape(349652, 3)
    
    # Inverse the scaling to get back to the original feature space
    #recov_data_original_frame = scaler.inverse_transform(recovered_scaled_data)

    # Compute error or perform further operations on recov_data here
    error[i] = np.mean(((recovered_data - df.to_numpy())**2)**(0.5))

# Example: Print or save the result
print(error)
