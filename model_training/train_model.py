import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import Modelcheckpoint, EarlyyStoping
# CHANGE THIS PATH to where your dataset is
DATASET_PATH = r"C:\Users\Sivadharshini\Documents\plantVillage\PlantVillage\PlantVillage"

# Image preprocessing
image_gen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = image_gen.flow_from_directory(
    DATASET_PATH,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

val_data = image_gen.flow_from_directory(
    DATASET_PATH,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(train_data.num_classes, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
checkpoint = ModelCheckpoint(
    "best_model.h5",
    monitor="val_loss",
    save_best_only=True,verbose=1
                    
)early_stop =EarlyyStoping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)
# Train model
model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10;
    callbacks=[checkpoint, early_stop]
)

# Save model
model.save("model.h5")
print("✅ Model training complete and saved as model.h5")
