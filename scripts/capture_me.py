import cv2
import os

# 1. Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
save_path = os.path.join(current_dir, "..", "data", "authorized_users")

if not os.path.exists(save_path):
    os.makedirs(save_path)

# 2. Open Camera
cam = cv2.VideoCapture(0)
print("--- Camera Open ---")
print("Look at the camera and press 'S' to save your photo.")

while True:
    ret, frame = cam.read()
    if not ret:
        break
        
    cv2.imshow("Registration: Capture Your Face", frame)
    
    # Press 's' to save
    if cv2.waitKey(1) & 0xFF == ord('s'):
        file_name = os.path.join(save_path, "me.jpg")
        cv2.imwrite(file_name, frame)
        print(f"✅ Photo saved to: {file_name}")
        break

cam.release()
cv2.destroyAllWindows()