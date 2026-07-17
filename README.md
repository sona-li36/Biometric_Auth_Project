Multimodal Biometric Authentication System
Description: This project implements a two-factor biometric security system using Face Recognition and Keystroke Dynamics.

How it Works:

Image Biometrics: Uses the VGG-Face model via DeepFace to verify facial features against a stored anchor image.

Text Biometrics: Uses a K-Nearest Neighbors (KNN) classifier trained on the CMU Keystroke dataset to verify typing rhythm.

Fusion: Access is only granted if both modalities pass the verification threshold.