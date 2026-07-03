# p2.py

from tensorflow.keras import layers, models
from p1 import train_generator  # Import train_generator from p1.py

# Define the model using MobileNetV2
from tensorflow.keras.applications import MobileNetV2

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1024, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(train_generator.num_classes, activation='softmax')  # Using train_generator.num_classes
])

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


import pickle

# Train the model and store the history
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    epochs=10,
    validation_data=None,
)

# Save the model
save_path = r"C:\Users\Puspanjali\Desktop\m\my_model.keras"
model.save(save_path)
print(f"Model saved to {save_path}")

# Save the training history
history_path = r"C:\Users\Puspanjali\Desktop\m\train_history.pkl"
with open(history_path, 'wb') as f:
    pickle.dump(history.history, f)

print(f"Training history saved to {history_path}")
