
from pathlib import Path
import numpy as np
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "phrases"
MODEL_DIR = BASE_DIR / "models" / "phrases"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 30
FEATURES = 258

X = []
y = []

print("Loading phrase dataset...")

for phrase_dir in sorted(DATA_DIR.iterdir()):

    if not phrase_dir.is_dir():
        continue

    phrase = phrase_dir.name

    for file_path in sorted(phrase_dir.glob("*.npy")):

        sequence = np.load(file_path)

        if sequence.shape != (SEQUENCE_LENGTH, FEATURES):
            print("Skipping invalid file:", file_path)
            continue

        if not np.isfinite(sequence).all():
            print("Skipping invalid values:", file_path)
            continue

        X.append(sequence)
        y.append(phrase)

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("Dataset shape:", X.shape)
print("Total samples:", len(y))
print("Classes:", sorted(set(y)))

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Save labels
labels_path = MODEL_DIR / "phrase_labels.json"

with open(labels_path, "w") as file:
    json.dump(encoder.classes_.tolist(), file, indent=4)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Build LSTM model
model = Sequential([
    Input(shape=(SEQUENCE_LENGTH, FEATURES)),

    LSTM(128, return_sequences=True),
    Dropout(0.30),

    LSTM(64),
    Dropout(0.30),

    Dense(64, activation="relu"),
    Dropout(0.20),

    Dense(len(encoder.classes_), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Training callbacks
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    MODEL_DIR / "isl_phrase_model.keras",
    monitor="val_loss",
    save_best_only=True
)

print("\nStarting LSTM training...")

history = model.fit(
    X_train,
    y_train,
    validation_split=0.20,
    epochs=100,
    batch_size=8,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

# Evaluate model
print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(X_test, y_test)

print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")

# Classification report
predictions = model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predicted_labels,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    )
)

print("\nPhrase model training completed!")
print("Model saved:", MODEL_DIR / "isl_phrase_model.keras")
print("Labels saved:", labels_path)
