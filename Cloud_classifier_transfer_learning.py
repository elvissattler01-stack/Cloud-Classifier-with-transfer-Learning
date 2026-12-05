from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

#define paths helping to load data
BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = BASE_DIR / "train.csv"
TRAIN_IMAGE_DIR = BASE_DIR / "clouds" / "train"
TEST_CSV = BASE_DIR / "test.csv"
TEST_IMAGE_DIR = BASE_DIR / "clouds" / "test"
MODEL_PATH = BASE_DIR / "cloud_classifier_efficientnet.keras"
PREDICTIONS_PATH = BASE_DIR / "submission_transfer_learning.csv"
#define image features and training parameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
HEAD_EPOCHS = 10
FINE_TUNE_EPOCHS = 15
FINE_TUNE_LAYERS = 30
SEED = 42

# function to use in dataset maker, load and preprocess
def load_image(path, label=None, sample_weight=None):
    image = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = keras.applications.efficientnet.preprocess_input(image)

    if label is None:
        return image
    if sample_weight is None:
        return image, label
    return image, label, sample_weight

# function to make dataset from dataframe, with optional class weights for imbalanced training datasets, training set gets shuffled
def make_dataset(frame, training=False, class_weights=None):
    paths = frame["image"].astype(str).to_numpy()
    labels = frame["class_index"].to_numpy(dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(frame),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    if class_weights is None:
        dataset = dataset.map(
            lambda path, label: load_image(path, label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        weights = np.asarray([class_weights[int(label)] for label in labels], dtype=np.float32)
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
        if training:
            dataset = dataset.shuffle(
                buffer_size=len(frame),
                seed=SEED,
                reshuffle_each_iteration=True,
            )
        dataset = dataset.map(
            lambda path, label, weight: load_image(path, label, weight),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# function to combine trainable head with pretrained EfficientNetB0 base model, with data augmentation and dropout for regularization and generalization
def build_model(num_classes):
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )
    base_model = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    base_model.trainable = False

    x = augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = keras.Model(inputs, outputs, name="cloud_classifier_efficientnet")
    return model, base_model

# compiling model with sparse categorical crossentropy loss since entries are not one-hot encoded
def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

# callbacks to ensure early stopping and learning rate reduction on plateau for stagnationof the validation loss
def make_callbacks():
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        ),
    ]


def main():
    keras.utils.set_random_seed(SEED)

    data = pd.read_csv(TRAIN_CSV)
    required_columns = {"id", "label"}
    if not required_columns.issubset(data.columns):
        raise ValueError(f"{TRAIN_CSV.name} must contain columns {sorted(required_columns)}")
    if data["label"].isna().any():
        raise ValueError("The training labels contain missing values.")

    class_labels = sorted(data["label"].unique().tolist())
    label_to_index = {label: index for index, label in enumerate(class_labels)}
    data["class_index"] = data["label"].map(label_to_index).astype(np.int32)
    data["image"] = data["id"].map(lambda name: TRAIN_IMAGE_DIR / str(name))

    missing_images = data.loc[~data["image"].map(Path.exists), "image"]
    if not missing_images.empty:
        raise FileNotFoundError(
            f"{len(missing_images)} training images were not found. "
            f"First missing file: {missing_images.iloc[0]}"
        )
# create stratified training and validation dataframes and compute class weights for imbalanced training dataframes
    train_df, val_df = train_test_split(
        data,
        test_size=0.2,
        stratify=data["class_index"],
        random_state=SEED,
    )
    class_indices = np.arange(len(class_labels))
    weights = compute_class_weight(
        class_weight="balanced",
        classes=class_indices,
        y=train_df["class_index"],
    )
    class_weights = dict(zip(class_indices, weights))
# create datasets, build and compile model
    train_ds = make_dataset(train_df, training=True, class_weights=class_weights)
    val_ds = make_dataset(val_df)
    model, base_model = build_model(num_classes=len(class_labels))
    model.summary()
# train custom classification head
    compile_model(model, learning_rate=1e-3)
    print("\nTraining the new classification head")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=HEAD_EPOCHS,
        callbacks=make_callbacks(),
    )
# train fine-tuning the upper layers of the pretrained EfficientNetB0 base model, while freezing the lower layers and batch normalization layers
    print("\nFine-tuning the upper EfficientNet layers")
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    compile_model(model, learning_rate=1e-5)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=make_callbacks(),
    )
# create classification report with known validation set 
    print("\nValidation results")
    val_probabilities = model.predict(val_ds, verbose=1)
    val_predictions = np.argmax(val_probabilities, axis=1)
    val_labels = val_df["class_index"].to_numpy()
    print(
        classification_report(
            val_labels,
            val_predictions,
            labels=class_indices,
            target_names=[str(label) for label in class_labels],
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print(confusion_matrix(val_labels, val_predictions, labels=class_indices))
# save model and make predictions on test set, saving them to a CSV file
    model.save(MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")

    test_data = pd.read_csv(TEST_CSV)
    if "id" not in test_data.columns:
        raise ValueError(f"{TEST_CSV.name} must contain an 'id' column.")
    test_paths = test_data["id"].map(lambda name: TEST_IMAGE_DIR / str(name))
    missing_test_images = test_paths.loc[~test_paths.map(Path.exists)]
    if not missing_test_images.empty:
        raise FileNotFoundError(
            f"{len(missing_test_images)} test images were not found. "
            f"First missing file: {missing_test_images.iloc[0]}"
        )

    test_ds = tf.data.Dataset.from_tensor_slices(test_paths.astype(str).to_numpy())
    test_ds = test_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_probabilities = model.predict(test_ds, verbose=1)
    test_data["predict"] = [
        class_labels[index] for index in np.argmax(test_probabilities, axis=1)
    ]
    test_data.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Saved predictions to: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
