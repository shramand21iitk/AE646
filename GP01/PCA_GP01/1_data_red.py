import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('D:/AE646/GP01/0045.csv')

# Convert relevant columns to numpy arrays
p1 = df['p'].to_numpy()
ux1 = df['u'].to_numpy()
uy1 = df['v'].to_numpy()
x1 = df['x'].to_numpy()
y1 = df['y'].to_numpy()


# Apply boolean indexing to remove unwanted points
mask1 = (x1 > -3) & (x1 < 3) & (y1 > -3) & (y1 < 3)

# Filter arrays using the mask
x1, y1 = x1[mask1], y1[mask1]
ux1, uy1, p1 = ux1[mask1], uy1[mask1], p1[mask1]

# Create dictionaries and dataframes
dict1 = {'X': x1, 'Y': y1, 'u': ux1, 'v': uy1, 'P': p1}
df3 = pd.DataFrame(dict1)

# Save the filtered data to CSV files
df3.to_csv('D:/AE646/GP01/0045_trunc_dat.csv', index=False)
