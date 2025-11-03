from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import logging
import traceback
from flask_cors import CORS

# -----------------------------
# Flask App Initialization
# -----------------------------
app = Flask(__name__)
CORS(app)  # Enables frontend-backend communication

# -----------------------------
# Logging Configuration
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s]: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# -----------------------------
# Model and Scaler Loading
# -----------------------------
try:
    with open('best_model.pkl', 'rb') as f:
        best_model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    logger.info("✅ Model and scaler loaded successfully.")
except Exception as e:
    logger.error(f"❌ Error loading model or scaler: {e}")
    logger.error(traceback.format_exc())
    raise SystemExit("Failed to start server due to model loading error.")

# -----------------------------
# Define Required Input Fields
# -----------------------------
required_fields = [
    'T_inlet', 'P_inlet', 'Q_gas', 'Q_oil', 'Q_water',
    'D_pipe', 'T_seawater', 'P_seawater', 'gas_gravity', 'oil_API'
]

# -----------------------------
# Home Route (Render HTML Page)
# -----------------------------
@app.route('/')
def home():
    """Render the main frontend page."""
    return render_template('index.html')

# -----------------------------
# Health Check Endpoint
# -----------------------------
@app.route('/healthcheck', methods=['GET'])
def healthcheck():
    """Endpoint to verify the API health."""
    return jsonify({'status': 'healthy', 'message': 'API is running successfully.'})

# -----------------------------
# Prediction Endpoint
# -----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Validate JSON input
        if not data:
            return jsonify({'error': 'No input data provided'}), 400

        # Check for missing fields
        missing = [field for field in required_fields if field not in data]
        if missing:
            return jsonify({'error': f"Missing required fields: {missing}"}), 400

        # Convert input into DataFrame
        new_data = pd.DataFrame([data])

        # Scale and predict
        new_data_scaled = scaler.transform(new_data)
        prediction = best_model.predict(new_data_scaled)

        # Convert prediction to float safely
        prediction_value = float(prediction[0]) if hasattr(prediction, "__getitem__") else float(prediction)

        # Determine result label
        result = "Positive Hydrate Formation" if prediction_value > 0.5 else "Negative Hydrate Formation"

        # Prepare and return response
        response = {
            'input': data,
            'prediction_value': prediction_value,
            'result': result
        }

        logger.info(f"✅ Prediction successful: {response}")
        return jsonify(response)

    except Exception as e:
        logger.error(f"❌ Error during prediction: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Internal Server Error',
            'details': str(e)
        }), 500

# -----------------------------
# Run Flask App (Local Mode)
# -----------------------------
if __name__ == '__main__':
    logger.info("🚀 Starting Flask API server on http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
