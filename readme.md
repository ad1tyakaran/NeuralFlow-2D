
# NeuralFlow-2D: Aerodynamic Surrogate Modeling

## Project Overview

DeepLearWing is a machine learning-based surrogate model designed to predict aerodynamic coefficients (Lift, Drag, and Moment) for 2D airfoil geometries in real-time. By leveraging a deep dense neural network trained on a dataset of Computational Fluid Dynamics (CFD) results, this system reduces the computational cost of aerodynamic analysis from minutes (using traditional solvers) to milliseconds, enabling rapid design iteration and optimization.

## System Architecture

The solution consists of two primary pipelines:

1. **Data Preprocessing Pipeline (ETL):**
* Ingests raw coordinate data from `DeepLearWing.csv`.
* Parses string-based coordinate vectors into numerical arrays.
* Standardizes geometry vectors by filtering for a consistent coordinate count (Standard Length: 33 points).
* Exports a cleaned, verified dataset for training.


2. **Deep Learning Inference Engine:**
* **Input Layer:** 35 features (33 geometric Y-coordinates, Angle of Attack, Reynolds Number).
* **Hidden Layers:** Multi-layer Perceptron (MLP) with dimensions [256, 256, 128, 64] using ReLU activation.
* **Output Layer:** 3 continuous variables (, , ).
* **Optimization:** Adam optimizer with Mean Squared Error (MSE) loss function.



## Prerequisites

* Python 3.8+
* TensorFlow
* Pandas
* NumPy
* Scikit-learn
* Joblib

## Installation

1. Clone the repository to your local machine.
2. Install the required dependencies:

```bash
pip install pandas numpy tensorflow scikit-learn joblib

```

## Usage

### 1. Data Cleaning

Before training, the raw dataset must be processed to ensure vector consistency. Run the processing script to generate the clean dataset.

```bash
python process_data.py

```

* **Input:** `DeepLearWing.csv`
* **Output:** `clean_dataset.csv` (Filtered for uniform vector length).

### 2. Model Training

Execute the training script to compile the model and serialize the scaling logic.

```bash
python train_model.py

```

* **Artifacts Generated:**
* `airfoil_predictor.h5`: The compiled Keras model.
* `scaler.pkl`: The serialized StandardScaler object for input normalization.



### 3. Inference

To generate predictions, load the saved artifacts and pass a normalized input vector containing the shape coordinates, angle of attack, and Reynolds number.

```python
import tensorflow as tf
import joblib

model = tf.keras.models.load_model("airfoil_predictor.h5")
scaler = joblib.load("scaler.pkl")

# Example inference logic here

```

## Performance Metrics

The model is evaluated using Mean Squared Error (MSE) and Mean Absolute Error (MAE) on a held-out test set (10% of the corpus).

* **Training Split:** 90%
* **Testing Split:** 10%
* **Normalization:** Standard scaling applied to all input features (Zero mean, Unit variance).

## License

Distributed under the MIT License. See LICENSE for more information.# NeuralFlow-2D
