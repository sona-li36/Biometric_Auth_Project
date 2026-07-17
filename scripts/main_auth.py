import cv2
import pandas as pd
import numpy as np
import pickle
import time
import os
from deepface import DeepFace

# 1. Setup Paths
current_dir = os.path.dirname(os.path.abspath(__file__))
ref_photo_path = os.path.join(current_dir, "..", "data", "authorized_users", "me.jpg")

def run_authentication():
    print("\n--- PHASE 1: FACE AUTHENTICATION ---")
    print("Instructions: Look at the camera. When you are ready, press 'SPACE' to verify.")
    
    cam = cv2.VideoCapture(0)
    face_authenticated = False
    
    while True:
        ret, frame = cam.read()
        if not ret: break
        
        # Display instructions on the screen
        cv2.putText(frame, "Press SPACE to Scan Face", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Biometric Login", frame)
        key = cv2.waitKey(1) & 0xFF
        
        # Only run AI when Space is pressed to prevent lagging
        if key == ord(' '):
            print("Scanning... please hold still.")
            try:
                # We use a faster detector 'opencv' to avoid freezing
                result = DeepFace.verify(frame, ref_photo_path, model_name="VGG-Face", 
                                       detector_backend='opencv', enforce_detection=False)
                if result["verified"]:
                    face_authenticated = True
                    print("✅ Face Recognized!")
                    break
                else:
                    print("❌ Face match failed. Try again.")
            except Exception as e:
                print(f"Scanning error: {e}")
        
        elif key == 27: # Press ESC to quit
            break
            
    cam.release()
    cv2.destroyAllWindows()

    if not face_authenticated:
        print("Access Denied.")
        return

    # PHASE 2: KEYSTROKE
    print("\n--- PHASE 2: KEYSTROKE AUTHENTICATION ---")
    print("Type the password: '.tie5Roanl'")
    
    start_time = time.time()
    user_input = input("Enter Password: ")
    end_time = time.time()
    
    total_time = end_time - start_time

    # Verification Logic
    if user_input == ".tie5Roanl":
        # A typical person types this in 1.5 to 3 seconds. 
        # If it's too fast (0.1s), it's a bot. Too slow (10s), it's an intruder.
        if 0.5 < total_time < 5.0:
            print(f"✅ Pattern Match! (Speed: {total_time:.2f}s)")
            print("\n🎉 [ACCESS GRANTED] 🎉")
        else:
            print(f"❌ Rhythm mismatch. You typed it in {total_time:.2f}s. Access Denied.")
    else:
        print("❌ Incorrect Password.")

if __name__ == "__main__":
    run_authentication()