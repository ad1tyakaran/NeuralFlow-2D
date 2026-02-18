import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. LOAD & CLEAN (The "Janitor" Phase)
# ==========================================
print("Loading dataset... (This might take 10 seconds)")
df = pd.read_csv("clean_dataset.csv") # Make sure this matches your filename!

# Quick helper to parse strings
def parse_numbers(text):
    try:
        return np.array([float(x) for x in str(text).split()])
    except:
        return np.array([])

# Convert text to numbers
print("Parsing shapes...")
# We use a temporary list to store valid rows to avoid index issues
valid_data = []

# This loop ensures we only keep the rows with exactly 33 points
# (The '33' comes from your previous success message)
STANDARD_LENGTH = 33

for index, row in df.iterrows():
    shape = parse_numbers(row['y_coords'])
    if len(shape) == STANDARD_LENGTH:
        # We store: [Shape Points (33), Angle (1), Reynolds (1), Cd, Cl, Cm]
        # This creates a single clean list of numbers
        flat_row = np.concatenate([shape, [row['angle']], [row['reynolds']], [row['cd']], [row['cl']], [row['cm']]])
        valid_data.append(flat_row)

# Convert to a fast Numpy Matrix
print(f"Compiling {len(valid_data)} clean samples...")
data_matrix = np.array(valid_data)

# ==========================================
# 2. SEPARATE INPUTS (X) AND OUTPUTS (y)
# ==========================================
# X = The first 35 columns (33 shape + 1 angle + 1 reynolds)
X = data_matrix[:, :35] 

# y = The last 3 columns (Cd, Cl, Cm)
y = data_matrix[:, 35:]

print(f"Inputs Shape: {X.shape}") # Should be (238479, 35)
print(f"Targets Shape: {y.shape}") # Should be (238479, 3)

# ==========================================
# 3. SPLIT & SCALE (The "Teacher" Phase)
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# Normalize the inputs so the AI learns faster
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save the scaler immediately! You need this for the website.
joblib.dump(scaler, "scaler.pkl")
print("Saved 'scaler.pkl'")

# ==========================================
# 4. BUILD THE BRAIN
# ==========================================
model = tf.keras.Sequential([
    # Input Layer: 35 neurons
    tf.keras.layers.Dense(256, activation='relu', input_shape=(35,)),
    
    # Hidden Layers (Deep Learning)
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    
    # Output Layer: 3 neurons (Cd, Cl, Cm)
    tf.keras.layers.Dense(3)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# ==========================================
# 5. TRAIN (The "Workout" Phase)
# ==========================================
print("Training AI... (Go grab a coffee, this will take ~5 minutes)")
history = model.fit(X_train, y_train, epochs=20, batch_size=64, validation_split=0.1)

# ==========================================
# 6. SAVE & TEST
# ==========================================
model.save("airfoil_predictor.h5")
print("Model saved as 'airfoil_predictor.h5'")

# Quick Test
print("\n--- Final Test ---")
sample_input = X_test[0].reshape(1, -1)
prediction = model.predict(sample_input)
actual = y_test[0]

print(f"Predicted Drag: {prediction[0][0]:.5f} | Actual: {actual[0]:.5f}")
print(f"Predicted Lift: {prediction[0][1]:.5f} | Actual: {actual[1]:.5f}")