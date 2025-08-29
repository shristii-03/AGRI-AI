from flask import Flask, request, jsonify, render_template
import os
import numpy as np
import joblib
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
from flask_cors import CORS

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
CORS(app)  # Allow cross-origin requests for React frontend

# Load models
fertilizer_model = joblib.load("fertilizer_model.pkl")
disease_model = load_model("plant_disease_model.h5")

# Load crop mapping
with open("crop_mapping.json") as f:
    crop_mapping = json.load(f)

# Disease classes (update as per your model)
class_names = ['Apple___Black_rot', 'Apple___healthy', 'Corn___Cercospora_leaf_spot',
               'Corn___Common_rust', 'Corn___healthy']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_disease():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = disease_model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = float(np.max(prediction))

    return jsonify({
        'predicted_class': predicted_class,
        'confidence': round(confidence, 4)
    })

@app.route('/recommend-fertilizer', methods=['POST'])
def recommend_fertilizer():
    try:
        data = request.json
        crop = data.get("crop")
        N, P, K = data.get("N"), data.get("P"), data.get("K")

        crop_code = crop_mapping.get(crop.lower(), -1)
        if crop_code == -1:
            return jsonify({"error": "Invalid crop name"}), 400

        features = np.array([[crop_code, N, P, K]])
        prediction = fertilizer_model.predict(features)[0]

        return jsonify({"recommended_fertilizer": prediction})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True, port=5000)
