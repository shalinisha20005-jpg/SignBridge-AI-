
import os
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
DATA_PATH = "data/dynamic"
MODEL_PATH = "models/dynamic/isl_dynamic_model.keras"
LABEL_PATH = "models/dynamic/dynamic_labels.npy"

SEQUENCE_LENGTH = 30
FEATURES = 63

# Load dataset
print("Loading dynamic sign dataset...")

X = []
y = []

for sign in ["J", "Z"]:

    sign_path = os.path.join(DATA_PATH, sign)

    if not os.path.isdir(sign_path):
        raise FileNotFoundError(
            f"Dataset folder not found: {sign_path}"
        )

    files = sorted(
        file for file in os.listdir(sign_path)
        if file.endswith(".npy")
    )

    for filename in files:

        sequence = np.load(
            os.path.join(sign_path, filename)
        )

        if sequence.shape != (SEQUENCE_LENGTH, FEATURES):
            print("Skipping invalid sequence:", filename)
            continue

        X.append(sequence)
        y.append(sign)

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("Dataset shape:", X.shape)
print("Labels:", np.unique(y, return_counts=True))

if len(X) < 10 or len(np.unique(y)) < 2:
    raise ValueError("Insufficient data for training.")

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# Build LSTM model
model = tf.keras.Sequential([
    tf.keras.layers.Input(
        shape=(SEQUENCE_LENGTH, FEATURES)
    ),

    tf.keras.layers.LSTM(
        64,
        return_sequences=True
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.LSTM(32),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        32,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        len(encoder.classes_),
        activation="softmax"
    )
])

# Compile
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

# Train
print("\nStarting LSTM training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=8,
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

print(
    "\nTest Accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predicted_classes,
        target_names=encoder.classes_,
        zero_division=0
    )
)

# Save model and labels
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

model.save(MODEL_PATH)
np.save(LABEL_PATH, encoder.classes_)

print("\nLSTM model saved successfully!")
print("Model:", MODEL_PATH)
print("Labels:", LABEL_PATH)
