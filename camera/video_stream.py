# camera/video_stream.py
import cv2

def start_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Erro ao acessar a câmera.")
    return cap