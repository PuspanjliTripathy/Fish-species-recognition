from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing import image
import os
import pickle
import matplotlib.pyplot as plt





# Define the class labels (use the same as in p2.py)


def predict_fish_species(image_path):
    # Load the trained model
    model = load_model(r'C:\Users\Puspanjali\Desktop\mobilenetv2\my_model.keras')

    # Define class labels (replace with actual species names in your dataset)
    class_labels = ['Black Sea Sprat', 'Gilt-Head Bream', 'Hourse Mackerel', 'Red Mullet', 'Sea Bass','Shrimp','Striped Red Mullet','Trout']

    # Load and preprocess the image
    img = image.load_img(image_path, target_size=(224, 224))  # Resize image to 224x224
    img_array = image.img_to_array(img)  # Convert image to array
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = img_array / 255.0  # Normalize image (same as during training)

    # Predict the class probabilities
    predictions = model.predict(img_array)

    # Get the class index with the highest probability
    predicted_class_index = np.argmax(predictions)

    # Get the corresponding class label
    predicted_class_label = class_labels[predicted_class_index]

    return predicted_class_label

# Step 6: Example of Prediction
image_path = r'C:\Users\Puspanjali\Desktop\mobilenetv2\00033.png'  # Update with your image file path
predicted_species = predict_fish_species(image_path)
print(f"The predicted fish species is: {predicted_species}")

# Step 7: Visualize Training Results
history_path = r'C:\Users\Puspanjali\Desktop\m\train_history.pkl'  # Update path

if os.path.exists(history_path):
    # Load the saved history
    with open(history_path, 'rb') as file:
        history = pickle.load(file)

    # Plot training and validation accuracy
    plt.plot(history.get('accuracy', []), label='Training Accuracy')
    plt.plot(history.get('val_accuracy', []), label='Validation Accuracy')
    plt.title('Training vs Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend(loc='best')
    plt.show()

    # Plot training and validation loss
    plt.plot(history.get('loss', []), label='Training Loss')
    plt.plot(history.get('val_loss', []), label='Validation Loss')
    plt.title('Training vs Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend(loc='best')
    plt.show()
else:
    print(f"Error: Training history file not found at {history_path}")