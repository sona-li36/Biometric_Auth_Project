from sklearn.datasets import fetch_lfw_people
import os

# 1. This line automatically finds where your 'data' folder is
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, "..")
data_destination = os.path.join(project_root, "data")

print(f"--- Starting Download ---")
print(f"Target Folder: {data_destination}")

# 2. This downloads the faces into your 'data' folder
try:
    faces = fetch_lfw_people(data_home=data_destination, min_faces_per_person=70, resize=0.4)
    print(f"--- SUCCESS! ---")
    print(f"I found {len(faces.images)} face images.")
    print(f"Check your 'data' folder now; you will see the files there.")
except Exception as e:
    print(f"--- ERROR ---")
    print(f"Something went wrong: {e}")