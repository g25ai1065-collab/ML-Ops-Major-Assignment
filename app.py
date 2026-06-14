from flask import Flask, render_template, request
import joblib
from PIL import Image
import numpy as np

app = Flask(__name__)

# 1. Load your trained model
# Ensure 'savedmodel.pth' is in the same folder as app.py
model = joblib.load('savedmodel.pth')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        # 2. Get the file from the user's upload
        file = request.files['file']
        if file:
            # 3. Process the image (Resize/Grayscale to match your training data)
            img = Image.open(file).convert('L') # Convert to grayscale
            img = img.resize((64, 64))           # Resize to match Olivetti specs
            img_data = np.array(img).reshape(1, -1) / 255.0 # Flatten and normalize
            
            # 4. Predict
            prediction = model.predict(img_data)[0]
            
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    # Run the app on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)