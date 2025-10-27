# detection/face_detector.py
import dlib

# Inicializa o detector de rosto e o preditor de landmarks
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")

def get_landmarks(gray_frame):
    faces = detector(gray_frame)
    if faces:
        return predictor(gray_frame, faces[0])
    return None