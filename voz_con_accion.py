import speech_recognition as sr
from resemblyzer import VoiceEncoder, preprocess_wav
from pathlib import Path
import numpy as np
import os
import webbrowser
import simpleaudio as sa
import sys 

encoder = VoiceEncoder()

def grabar_muestra_personal(nombre_archivo="mi_voz.wav"):
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Habla para que el programa aprenda tu voz, tienes 5 segundos")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source, phrase_time_limit=5)
        with open(nombre_archivo, "wb") as f:
            f.write(audio.get_wav_data())
    print(f"Muestra de voz guardada como {nombre_archivo}")

def generar_embedding_personal(nombre_archivo="mi_voz.wav"):
    wav = preprocess_wav(Path(nombre_archivo))
    return encoder.embed_utterance(wav)

def reproducir_audio(nombre_archivo):
    wave_obj = sa.WaveObject.from_wave_file(nombre_archivo)
    play_obj = wave_obj.play()
    play_obj.wait_done()

def escuchar_y_verificar(embedding_tuyo, umbral=0.80):
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Habla para que el programa te reconozca...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source, phrase_time_limit=5)

    temp_file = "temp.wav"
    with open(temp_file, "wb") as f:
        f.write(audio.get_wav_data())

    wav = preprocess_wav(Path(temp_file))
    embedding_voz = encoder.embed_utterance(wav)

    similitud = np.dot(embedding_tuyo, embedding_voz) / (np.linalg.norm(embedding_tuyo) * np.linalg.norm(embedding_voz))

    if similitud >= umbral:
        print(f"Voz verificada (similitud: {similitud:.2f})")
        webbrowser.open("https://web.whatsapp.com")
        sys.exit() 
        
    else:
        print(f"Voz no reconocida como la tuya, se espera la siguiente voz (similitud: {similitud:.2f})")
        reproducir_audio("mi_voz.wav")

if __name__ == "__main__":
    # Validar si ya existe la muestra de voz
    if os.path.exists("mi_voz.wav"):
        respuesta = input("Ya existe una grabación de tu voz. ¿Deseas grabar otra? (s/n): ").lower()
        if respuesta == "s":
            grabar_muestra_personal()
    else:
        grabar_muestra_personal()

    embedding_tuyo = generar_embedding_personal()

    while True:
        escuchar_y_verificar(embedding_tuyo)