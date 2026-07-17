import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_curve, auc, accuracy_score
from sklearn.preprocessing import label_binarize
import os

# 1. Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "..", "data", "keystroke_data.csv")

def generate_graphs():
    if not os.path.exists(data_path):
        print("❌ Error: keystroke_data.csv not found in the data folder.")
        return

    # 2. Load Data
    df = pd.read_csv(data_path)
    X = df.drop(columns=['subject', 'session', 'index'], errors='ignore')
    # We'll simplify this to a Binary Classification for the ROC (User 1 vs Others)
    y = (df['subject'] == 's002').astype(int) 

    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 4. Train Model
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)
    
    # 5. Get Predictions
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"--- Metrics Calculated ---")
    print(f"Overall Accuracy: {accuracy * 100:.2f}%")

    # 6. Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) - Keystroke Biometrics')
    plt.legend(loc="lower right")
    
    # Save the graph
    save_path = os.path.join(current_dir, "..", "performance_metrics.png")
    plt.savefig(save_path)
    print(f"✅ Success! Graph saved as 'performance_metrics.png' in your project root.")

if __name__ == "__main__":
    generate_graphs()