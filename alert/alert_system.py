import winsound

def trigger_alert():
    duration = 1000  # milissegundos
    freq = 1000      # Hertz
    winsound.Beep(freq, duration)