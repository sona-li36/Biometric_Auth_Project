import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import os
import pickle

# 1. Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "..", "data", "keystroke_data.csv")
text_model_save_path = os.path.join(current_dir, "..", "data", "text_model.pkl")

def train_text_model():
    print("--- Training Keystroke Model ---")
    
    if not os.path.exists(data_path):
        print(f"❌ Error: {data_path} not found. Please add the CSV file.")
        return

    # Load the CMU Dataset
    df = pd.read_csv(data_path)
    
    # We use the timing columns (Hold time and Latency) as features (X)
    # And the 'subject' (User ID) as the target (y)
    X = df.drop(columns=['subject', 'session', 'index'], errors='ignore')
    y = df['subject']
    
    # We use K-Nearest Neighbors - a simple algorithm perfect for rhythm matching
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X, y)
    
    # Save the model
    with open(text_model_save_path, 'wb') as f:
        pickle.dump(model, f)
        
    print("✅ Success! Keystroke model trained and saved.")
    print(f"Model saved to: {text_model_save_path}")

if __name__ == "__main__":
    train_text_model()