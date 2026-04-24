import tensorflow as tf
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -----------------------
# 1. Dataset paths
# -----------------------
train_dir = "dataset/train"
test_dir = "dataset/test"

# -----------------------
# 2. Image settings
# -----------------------
img_size = 150  # Increased from 100 for more detail
batch_size = 32
num_classes = 3

# -----------------------
# 3. Data loading (Keras 3 compatible)
# -----------------------
train_data = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(img_size, img_size),
    batch_size=batch_size,
    label_mode='categorical'
)

print("Class names:", train_data.class_names)

# ADD THIS BLOCK HERE
with open("labels.txt", "w") as f:
    for name in train_data.class_names:
        f.write(name + "\n")

test_data = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(img_size, img_size),
    batch_size=batch_size,
    label_mode='categorical'
)

# Prefetch for better training performance
train_data = train_data.prefetch(tf.data.AUTOTUNE)
test_data = test_data.prefetch(tf.data.AUTOTUNE)

# -----------------------
# 4. Data augmentation (replaces ImageDataGenerator)
# -----------------------
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.07),        # ~25 degrees
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomTranslation(0.15, 0.15),
    tf.keras.layers.RandomBrightness(0.3),
    tf.keras.layers.RandomContrast(0.2),
])

# -----------------------
# 5. MobileNetV2 Transfer Learning
# -----------------------
# Load MobileNetV2 pretrained on ImageNet (without the top classification layer)
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(img_size, img_size, 3)
)

# Freeze the base model so we don't destroy pretrained features
base_model.trainable = False

# Build our classifier on top
# - Rescaling normalizes pixels from [0,255] to [0,1]
# - Augmentation layers only apply during training, not inference
model = tf.keras.models.Sequential([
    tf.keras.layers.Rescaling(1./127.5, offset=-1),
    data_augmentation,
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# -----------------------
# 6. Compile model
# -----------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

model.summary()

# -----------------------
# 7. Callbacks
# -----------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6
)

# -----------------------
# 8. Train model (head only)
# -----------------------
print("\n--- Phase 1: Training classifier head ---")
model.fit(
    train_data,
    epochs=15,
    validation_data=test_data,
    callbacks=[early_stop, reduce_lr]
)

# -----------------------
# 9. Fine-tune top layers of MobileNetV2
# -----------------------
print("\n--- Phase 2: Fine-tuning top layers ---")
base_model.trainable = True

# Freeze all layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Recompile with a lower learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    train_data,
    epochs=15,
    validation_data=test_data,
    callbacks=[early_stop, reduce_lr]
)

# -----------------------
# 10. Save model
# -----------------------
model.save("fruit_veg_model.keras")

print("\nModel training complete and saved!")
