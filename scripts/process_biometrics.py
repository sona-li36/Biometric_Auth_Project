from deepface import DeepFace
import os
import pickle

# 1. Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
my_photo_path = os.path.join(current_dir, "..", "data", "authorized_users", "me.jpg")
model_save_path = os.path.join(current_dir, "..", "data", "face_model.pkl")

def train_face_model():
    print("--- Extracting Face Features using DeepFace ---")
    
    try:
        # DeepFace finds the face and turns it into a mathematical representation (embedding)
        # We use 'VGG-Face' as it is very reliable
        embedding_objs = DeepFace.represent(img_path=my_photo_path, model_name="VGG-Face")
        
        if len(embedding_objs) > 0:
            my_encoding = embedding_objs[0]["embedding"]
            
            # Save the numbers to a file
            with open(model_save_path, 'wb') as f:
                pickle.dump(my_encoding, f)
                
            print("✅ Success! Your face has been converted to a mathematical model.")
            print(f"Model saved to: {model_save_path}")
        else:
            print("❌ Error: No face found in the photo.")
            
    except Exception as e:
        print(f"❌ Error during processing: {e}")

if __name__ == "__main__":
    train_face_model()