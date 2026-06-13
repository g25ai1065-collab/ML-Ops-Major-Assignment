import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def evaluate_model():
    # 1. Load the dataset (Use same parameters as Train.py)
    data = fetch_olivetti_faces()
    X = data.data
    y = data.target
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 2. Load the saved model
    classifier = joblib.load('savedmodel.pth')

    # 3. Generate predictions
    predictions = classifier.predict(X_test)

    # 4. Calculate and display accuracy
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model Test Accuracy: {accuracy * 100:.2f}%")

if __name__ == "__main__":
    evaluate_model()