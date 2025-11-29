import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

df1= pd.read_csv('D:/AE646/GP01/0045_trunc_dat.csv')
df = df1[['u', 'v', 'P']]
data_matrix = df.to_numpy()
reshaped_data = data_matrix.reshape(14321, 69)
pca = PCA(n_components=69)
pca_data = pca.fit_transform(reshaped_data)
eigenvalues = pca.explained_variance_
eigenvalues = np.flip(eigenvalues)
cumulative_eigenvalues = np.cumsum(eigenvalues)
error = np.zeros(69)

for i in range(0, 69):
    columns_to_zero = np.arange(68, 68-i, -1)
    modified_pca_data = np.copy(pca_data) 
    modified_pca_data[:, columns_to_zero] = 0
    recovered_scaled_data = pca.inverse_transform(modified_pca_data)
    recovered_data = recovered_scaled_data.reshape(329383, 3)
    error[i] = np.mean(((recovered_data - df.to_numpy())**2)**(0.5))
    '''
    pca_df = pd.DataFrame(data=recovered_data, columns=['u', 'v', 'P'])
    final_df = pd.concat([df1[['X', 'Y']], pca_df], axis=1)
    final_df['Z'] = 0
    final_df.to_csv(f'D:/AE646/GP01/0045_PCA_dat{69-i}.csv')
    '''
'''
error = np.flip(error)
plt.figure(figsize=(10, 6))
plt.plot(np.arange(1, 70), error, marker='o', linestyle='-', color='b')
plt.title('Mean Squared Error vs. Modes')
plt.xlabel('Modes')
plt.ylabel('MSE')
plt.grid(True)
plt.show()
'''

error = np.flip(cumulative_eigenvalues)
plt.figure(figsize=(10, 6))
plt.plot(np.arange(1, 70), error, marker='o', linestyle='-', color='b')
plt.title('Cumulative sum of eigenvalues')
plt.xlabel('Mode')
plt.ylabel('CumSum')
plt.grid(True)
plt.show()