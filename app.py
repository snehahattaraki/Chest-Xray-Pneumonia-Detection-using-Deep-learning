from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from PIL import Image
import numpy as np
import io

# Initialize the Flask application
app = Flask(__name__)

# Load the trained Keras model
model = tf.keras.models.load_model('vgg16_chest_xray_model.keras')

def preprocess_image(image_bytes):
    """Takes image bytes, preprocesses them, and prepares them for the model."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize((150, 150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route('/')
def home():
    """Renders the main HTML page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receives an image, predicts, and returns the result as JSON."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400

    try:
        image_bytes = file.read()
        processed_image = preprocess_image(image_bytes)
        
        prediction = model.predict(processed_image)
        probability = float(prediction[0][0])

        if probability > 0.5:
            result = "Pneumonia"
            confidence = f"{probability*100:.2f}%"
        else:
            result = "Normal"
            confidence = f"{(1-probability)*100:.2f}%"
        
        # This sends the JSON data that your JavaScript needs
        return jsonify({'result': result, 'confidence': confidence})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)