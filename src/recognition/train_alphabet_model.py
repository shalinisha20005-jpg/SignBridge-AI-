
import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Paths
DATASET_PATH = "data/processed/isl_alphabet_landmarks.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
print("Loading ISL alphabet dataset...")

data = pd.read_csv(DATASET_PATH)

X = data.drop("label", axis=1).values.astype("float32")
y = data["label"].values

# Encode alphabet labels
classes = sorted(np.unique(y))
label_to_id = {label: i for i, label in enumerate(classes)}

y_encoded = np.array([label_to_id[label] for label in y])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build neural network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(32, activation="relu"),

    tf.keras.layers.Dense(
        len(classes),
        activation="softmax"
    )
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

print("\nStarting model training...\n")

# Train
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)

# Evaluate
print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

predictions = model.predict(X_test, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)

print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predicted_classes,
        labels=np.arange(len(classes)),
        target_names=classes,
        zero_division=0
    )
)

# Save trained model
model.save(
    os.path.join(MODEL_DIR, "isl_alphabet_model.keras")
)

# Save scaler
joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "alphabet_scaler.pkl")
)

# Save class labels
with open(
    os.path.join(MODEL_DIR, "alphabet_labels.json"),
    "w"
) as file:
    json.dump(classes, file)

print("\nModel and supporting files saved successfully!")
print("Location:", MODEL_DIR)
