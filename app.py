from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

app = Flask(__name__)

# Load the pre-trained model
# model = tf.keras.models.load_model('model/brain_tumor_model.h5')
model = tf.keras.models.load_model('brain_tumor_model.h5')
# Define classes
classes = ["No", "Yes"]

# Route for the home page
@app.route('/')
def index():
    return render_template('index.html')

# Route for handling image upload and prediction
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))
    
    # Save uploaded file
    filepath = os.path.join('static', 'uploaded_image.jpg')
    file.save(filepath)
    
    # Load image for prediction
    image = load_img(filepath, target_size=(224, 224))  # Adjust to your model's input size
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0  # Normalizing
    
    # Predict the class
    prediction = model.predict(image)
    predicted_class = classes[np.argmax(prediction)]
    
    return render_template('index.html', prediction=predicted_class, filepath=filepath)

if __name__ == '__main__':
    app.run(debug=True)
