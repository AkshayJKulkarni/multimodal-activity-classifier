import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def train_classifier(text_embeddings_path='text_embeddings.pkl', 
                    image_embeddings_path='image_embeddings.pkl',
                    labels_path='labels.pkl',
                    model_path='multimodal_classifier.pkl'):
    """Train multimodal classifier on concatenated embeddings."""
    
    # Load embeddings and labels
    text_embeddings = joblib.load(text_embeddings_path)
    image_embeddings = joblib.load(image_embeddings_path)
    labels = joblib.load(labels_path)
    
    # Concatenate embeddings to form multimodal vectors
    multimodal_features = np.hstack([text_embeddings, image_embeddings])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        multimodal_features, labels, test_size=0.2, random_state=42
    )
    
    # Train classifier
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(X_train, y_train)
    
    # Evaluate
    y_pred = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # Save model
    joblib.dump(classifier, model_path)
    print(f"Model saved to {model_path}")
    
    return classifier

if __name__ == "__main__":
    train_classifier()