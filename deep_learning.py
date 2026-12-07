"""
Optional TensorFlow/Keras MLP experiment.
Run after placing data/parkinsons.data in the project folder:
    pip install tensorflow
    python deep_learning.py
This is an educational experiment, not a clinical model.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
import tensorflow as tf

path = Path("data/parkinsons.data")
df = pd.read_csv(path)
y = df["status"].astype(int)
X = df.drop(columns=["status", "name"], errors="ignore").apply(pd.to_numeric, errors="coerce")
X = SimpleImputer(strategy="median").fit_transform(X)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
model.fit(X_train, y_train, epochs=60, batch_size=16, validation_split=0.2, verbose=1)
probabilities = model.predict(X_test, verbose=0).ravel()
predictions = (probabilities >= 0.5).astype(int)
print(classification_report(y_test, predictions, zero_division=0))
model.save("models/parkinsons_neural_network.keras")
