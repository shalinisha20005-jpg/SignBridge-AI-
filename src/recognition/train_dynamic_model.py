import os
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# ==================================================
# REPRODUCIBILITY
# ==================================================

np.random.seed(42)
tf.random.set_seed(42)

# ==================================================
# CONFIGURATION
# ==================================================

DATA_PATH = "data/dynamic"

MODEL_PATH = "models/dynamic/isl_dynamic_model.keras"

LABEL_PATH = "models/dynamic/dynamic_labels.npy"

SEQUENCE_LENGTH = 30

FEATURES = 63

# ==================================================
# LOAD DATASET
# ==================================================

print("\nSIGNBRIDGE AI - DYNAMIC MODEL TRAINING")
print("=" * 50)

X = []
y = []

# Automatically discover sign folders
signs = sorted([
    folder
    for folder in os.listdir(DATA_PATH)
    if os.path.isdir(
        os.path.join(DATA_PATH, folder)
    )
])

print("\nDetected signs:")
print(signs)

# ==================================================
# LOAD SEQUENCES
# ==================================================

for sign in signs:

    sign_path = os.path.join(
        DATA_PATH,
        sign
    )

    files = sorted([
        file
        for file in os.listdir(sign_path)
        if file.endswith(".npy")
    ])

    print(f"\nLoading {sign}: {len(files)} sequences")

    for filename in files:

        filepath = os.path.join(
            sign_path,
            filename
        )

        sequence = np.load(filepath)

        # Validate shape
        if sequence.shape != (
            SEQUENCE_LENGTH,
            FEATURES
        ):

            print(
                "Skipping invalid sequence:",
                filepath
            )

            continue

        # Validate numeric values
        if not np.isfinite(sequence).all():

            print(
                "Skipping invalid numeric sequence:",
                filepath
            )

            continue

        X.append(sequence)

        y.append(sign)

# ==================================================
# CONVERT TO NUMPY
# ==================================================

X = np.array(
    X,
    dtype=np.float32
)

y = np.array(y)

print("\nDataset Summary")
print("-" * 50)

print("Dataset shape:", X.shape)

print("Total sequences:", len(X))

print(
    "Number of classes:",
    len(np.unique(y))
)

print(
    "Labels:",
    np.unique(y)
)

# ==================================================
# VALIDATE DATASET
# ==================================================

if len(X) < 10:

    raise ValueError(
        "Insufficient training data."
    )

if len(np.unique(y)) < 2:

    raise ValueError(
        "At least two signs are required."
    )

# ==================================================
# ENCODE LABELS
# ==================================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

print("\nEncoded labels:")

for index, label in enumerate(
    encoder.classes_
):

    print(
        f"{index}: {label}"
    )

# ==================================================
# TRAIN / TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining samples:", len(X_train))

print("Testing samples:", len(X_test))

# ==================================================
# BUILD LSTM MODEL
# ==================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(
            SEQUENCE_LENGTH,
            FEATURES
        )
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

# ==================================================
# COMPILE
# ==================================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

# ==================================================
# CALLBACKS
# ==================================================

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=10,

    restore_best_weights=True

)

# ==================================================
# TRAIN
# ==================================================

print("\nStarting LSTM training...")

print("=" * 50)

history = model.fit(

    X_train,

    y_train,

    validation_split=0.20,

    epochs=100,

    batch_size=8,

    callbacks=[
        early_stopping
    ],

    verbose=1

)

# ==================================================
# EVALUATION
# ==================================================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(

    X_test,

    y_test,

    verbose=0

)

predictions = model.predict(

    X_test,

    verbose=0

)

predicted_classes = np.argmax(

    predictions,

    axis=1

)

print("\n" + "=" * 50)

print(
    "TEST ACCURACY:",
    round(test_accuracy * 100, 2),
    "%"
)

print(
    "TEST LOSS:",
    round(test_loss, 4)
)

print("\nCLASSIFICATION REPORT")

print("=" * 50)

print(

    classification_report(

        y_test,

        predicted_classes,

        target_names=encoder.classes_,

        zero_division=0

    )

)

# ==================================================
# SAVE MODEL
# ==================================================

os.makedirs(

    os.path.dirname(MODEL_PATH),

    exist_ok=True

)

model.save(MODEL_PATH)

np.save(

    LABEL_PATH,

    encoder.classes_

)

# ==================================================
# COMPLETION
# ==================================================

print("\n" + "=" * 50)

print("MODEL TRAINING COMPLETED!")

print("=" * 50)

print("Model saved:", MODEL_PATH)

print("Labels saved:", LABEL_PATH)

print("\nRecognized signs:")

for sign in encoder.classes_:

    print("-", sign)