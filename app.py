# Import Flask framework and utilities for rendering templates and handling form requests
from flask import Flask, render_template, request

# Import Binary to store images as binary data in MongoDB
from bson.binary import Binary

# Import NumPy for numerical operations
import numpy as np

# Import os for checking file existence
import os

# Import utility modules
from utils.database import collection         # MongoDB connection (already configured in database.py)
from utils.preprocess import preprocess_image  # Preprocessing function for images (resizing, normalization)
from config import IMAGE_SIZE                 # Fixed input size for CNN

# -----------------------------
# Initialize Flask App
# -----------------------------
app = Flask(__name__)  # Create a Flask application instance

# -----------------------------
# Home Page Route
# -----------------------------
@app.route("/")
def home():
    """
    Render the registration page when user visits the root URL
    """
    return render_template("register.html")  # Displays the registration form

# -----------------------------
# Register Person Route
# -----------------------------
@app.route("/register", methods=["POST"])
def register():
    """
    Handles the form submission for registering a person with multiple photos
    """

    # Get form data submitted by the user
    name = request.form["name"]      # Name input field
    age = request.form["age"]        # Age input field
    job = request.form["job"]        # Job input field
    phone = request.form["phone"]    # Phone input field
    address = request.form["address"]# Address input field

    # Get the uploaded image files (can be multiple images)
    files = request.files.getlist("photos")  # Returns a list of uploaded files

    # Auto-generate a unique label for this person by counting documents in collection
    label = collection.count_documents({})  # For example, first person → label 0

    # Convert each uploaded image to BSON binary for storage in MongoDB
    images_binary = [Binary(file.read()) for file in files]  # Read raw bytes and convert to Binary

    # Create a dictionary (MongoDB document) for this person
    person = {
        "name": name,
        "age": age,
        "job": job,
        "phone": phone,
        "address": address,
        "label": label,             # Unique label assigned
        "images": images_binary     # List of all uploaded images as binary
    }

    # Insert the person document into MongoDB
    collection.insert_one(person)

    # Return a simple success message to the user
    return "Person Registered Successfully!"

# -----------------------------
# Recognition Page Route
# -----------------------------
@app.route("/recognize")
def recognize_page():
    """
    Display the recognition page where user can upload an image to identify
    """
    return render_template("recognize.html")  # Shows the form to upload a photo for recognition

# -----------------------------
# Predict Person Route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle the uploaded photo, preprocess it, predict the person using CNN model,
    and return the corresponding person info
    """

    # Path to trained CNN model
    model_path = "model/face_model.h5"

    # Check if the model file exists before loading
    if not os.path.exists(model_path):
        return "Model not trained yet! Please run train_model.py first."

    # Import function to load trained Keras model
    from tensorflow.keras.models import load_model
    model = load_model(model_path)  # Load the trained CNN model

    # Read uploaded image from the form
    file = request.files["photo"]
    img = preprocess_image(file.read())  # Preprocess image (resize + normalize)

    # CNN expects input in batch form (even if only one image), so add batch dimension
    img = np.expand_dims(img, axis=0)  # Shape becomes (1, IMAGE_SIZE, IMAGE_SIZE, 3)

    # Predict the label probabilities using the CNN
    prediction = model.predict(img)  # Returns array of probabilities for each class

    # Choose the class with the highest probability
    predicted_label = np.argmax(prediction)

    # Fetch person info from MongoDB using the predicted label
    person = collection.find_one({"label": int(predicted_label)})

    if person:
        # Render result page and pass person info to template
        return render_template("result.html", person=person)
    else:
        # If predicted label not found in DB
        return "Unknown Person"

# -----------------------------
# Run Flask App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)

#flask,pymongo,tensorflow,opencv-python,numpy