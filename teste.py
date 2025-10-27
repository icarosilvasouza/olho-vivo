import simpleaudio as sa

def tocar_alerta():
    wave_obj = sa.WaveObject.from_wave_file("alert.wav")
    play_obj = wave_obj.play()
    play_obj.wait_done()

tocar_alerta()