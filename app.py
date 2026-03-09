from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
# Enable CORS so a frontend can communicate with this API
CORS(app) 

# Load the trained model and vectorizer into memory
try:
    model = joblib.load('fraud_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    print("Model and vectorizer loaded successfully!")
except Exception as e:
    print(f"Error loading model files: {e}")

@app.route('/api/check', methods=['POST'])
def check_email():
    try:
        # Get the JSON data sent from the frontend/client
        data = request.get_json()
        email_text = data.get('text', '')

        if not email_text:
            return jsonify({'error': 'No text provided'}), 400

        # Process the incoming text through our saved vectorizer
        vec_text = vectorizer.transform([email_text])
        
        # Make the prediction
        prediction = model.predict(vec_text)[0]
        
        # Get the confidence score (probability)
        probabilities = model.predict_proba(vec_text)[0]
        fraud_probability = probabilities[1]

        # Return the results as JSON
        return jsonify({
            'is_fraud': bool(prediction == 1),
            'fraud_probability': round(float(fraud_probability) * 100, 2),
            'status': 'Fraudulent/Spam' if prediction == 1 else 'Safe/Legitimate'
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Run the API on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)