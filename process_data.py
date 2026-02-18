import pandas as pd
import numpy as np

# 1. LOAD DATA
filename = "DeepLearWing.csv" 
df = pd.read_csv(filename)
print(f"Original Row Count: {len(df)}")

# 2. CONVERT & CHECK LENGTHS
def parse_numbers(text_string):
    # Convert "0.1 0.2" -> [0.1, 0.2]
    try:
        return np.array([float(x) for x in str(text_string).split()])
    except:
        return np.array([]) # Return empty if data is garbage

# Apply conversion to a temporary column
df['y_parsed'] = df['y_coords'].apply(parse_numbers)

# Calculate length of each row
df['num_points'] = df['y_parsed'].apply(len)

# 3. FIND THE STANDARD LENGTH
# We assume the most common length is the correct one
standard_length = df['num_points'].mode()[0]
print(f"Standard shape length seems to be: {standard_length} points")

# 4. FILTER BAD ROWS
# Keep only rows that match the standard length
df_clean = df[df['num_points'] == standard_length].copy()

dropped_count = len(df) - len(df_clean)
print(f"Dropped {dropped_count} rows because they had the wrong number of points.")
print(f"Clean Row Count: {len(df_clean)}")

# 5. CREATE THE MATRIX (Now it is safe!)
# Stack the clean arrays
y_matrix = np.stack(df_clean['y_parsed'].values)

print("\n--- Success! ---")
print(f"Final Matrix Shape: {y_matrix.shape}")
print("You are ready to train.")

# OPTIONAL: Save the clean version so you don't have to do this again
df_clean.to_csv("clean_dataset.csv", index=False)