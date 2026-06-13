import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

def train_and_save():
    # 1. Fetch data
    faces = fetch_olivetti_faces()
    X, y = faces.data, faces.target
    
    # 2. Split data (70% Train, 30% Test)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # 3. Initialize and train the model
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # 4. Save the model as a .pth file
    joblib.dump(model, 'savedmodel.pth')
    print("Model trained and saved successfully.")

if __name__ == "__main__":
    train_and_save()