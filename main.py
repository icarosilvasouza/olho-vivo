import cv2
import time
import threading
from collections import deque
from imutils import face_utils
from playsound import playsound
from camera.video_stream import start_camera
from detection.face_detector import get_landmarks
from detection.ear_calculator import calculate_ear

# === ALERTA SONORO COM PLAYSOUND ASSÍNCRONO ===
last_alert_time = 0
alert_min_interval = 6  # segundos

def trigger_alert():
    global last_alert_time
    if time.time() - last_alert_time < alert_min_interval:
        return
    last_alert_time = time.time()
    try:
        threading.Thread(target=playsound, args=("alert.wav",), daemon=True).start()
        print("[LOG] Alerta sonoro emitido.")
    except Exception as e:
        print(f"[ERRO] Falha ao tocar som: {e}")

def trigger_alert_async():
    trigger_alert()

# === PARÂMETROS DE DETECÇÃO ===
EAR_BASE_FRAMES = 50
ear_baseline = []
ear_history = deque(maxlen=10)
EYE_AR_THRESH = None
bocejo_last_time = 0
bocejo_cooldown = 3
sonolencia_last_time = 0
sonolencia_cooldown = 3

# === INICIA A CÂMERA ===
cap = start_camera()
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("[INFO] Monitoramento iniciado. Pressione 'q' para sair.")
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERRO] Falha ao capturar frame da câmera.")
        break

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    try:
        shape = get_landmarks(gray)
    except Exception as e:
        print(f"[ERRO] get_landmarks falhou: {e}")
        continue

    if shape:
        shape_np = face_utils.shape_to_np(shape)
        print("[LOG] Landmarks detectados.")

        (x, y, w, h) = cv2.boundingRect(shape_np)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

        leftEye = shape_np[42:48]
        rightEye = shape_np[36:42]
        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 255), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 255), 1)

        leftEAR = calculate_ear(leftEye)
        rightEAR = calculate_ear(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        ear_history.append(ear)
        print(f"[LOG] EAR calculado: {ear:.2f}")

        if EYE_AR_THRESH is None:
            ear_baseline.append(ear)
            cv2.putText(frame, "CALIBRANDO OLHOS...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if len(ear_baseline) >= EAR_BASE_FRAMES:
                media_ear = sum(ear_baseline) / len(ear_baseline)
                EYE_AR_THRESH = media_ear * 0.80
                print(f"[INFO] EAR médio: {media_ear:.2f}")
                print(f"[INFO] Limiar adaptado: {EYE_AR_THRESH:.2f}")
        else:
            smoothed_ear = sum(ear_history) / len(ear_history)

            mouth_open = 0
            try:
                if len(shape_np) >= 67:
                    top_lip = shape_np[62]
                    bottom_lip = shape_np[66]
                    mouth_open = abs(top_lip[1] - bottom_lip[1])
                    print(f"[LOG] Boca aberta: {mouth_open:.2f}")
                else:
                    print("[LOG] Pontos da boca não detectados.")
            except Exception as e:
                print(f"[ERRO] Falha ao calcular abertura da boca: {e}")

            # === DETECÇÃO DE SONOLÊNCIA COM COOLDOWN ===
            if smoothed_ear < EYE_AR_THRESH:
                if time.time() - sonolencia_last_time > sonolencia_cooldown:
                    trigger_alert_async()
                    sonolencia_last_time = time.time()
                    print("[LOG] Sonolência detectada.")
                cv2.putText(frame, "ALERTA: SONOLÊNCIA DETECTADA!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # === DETECÇÃO DE BOCEJO COM COOLDOWN ===
            if mouth_open > 25:
                if time.time() - bocejo_last_time > bocejo_cooldown:
                    trigger_alert_async()
                    bocejo_last_time = time.time()
                    print("[LOG] Bocejo detectado.")
                cv2.putText(frame, "ALERTA: BOCEJO DETECTADO!", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # === MÉTRICAS NA TELA ===
            cv2.putText(frame, f"EAR: {smoothed_ear:.2f}", (300, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Mouth: {mouth_open:.2f}", (300, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("OLHO VIVO - Monitoramento", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("[INFO] Encerrando monitoramento.")
        break

cap.release()
cv2.destroyAllWindows()