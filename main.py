import os
import json
import pickle
import random
import datetime
import webbrowser
import subprocess
import pyautogui
import pyttsx3
import speech_recognition as sr
import wikipedia
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ================= LOAD MODEL =================

with open("intents.json", "r") as file:
    intents = json.load(file)

model = load_model("model/chat_model.h5")

with open("model/tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

with open("model/label_encoder.pkl", "rb") as file:
    label_encoder = pickle.load(file)

MAX_LEN = 20


# ================= SPEAK FUNCTION =================

def speak(text):
    print("Jarvis:", text)
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)

    voices = engine.getProperty("voices")
    if len(voices) > 1:
        engine.setProperty("voice", voices[1].id)

    engine.say(text)
    engine.runAndWait()


# ================= LISTEN FUNCTION =================

def listen():
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        print("Listening...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        audio = recognizer.listen(source)

    try:
        command = recognizer.recognize_google(audio)
        command = command.lower()
        print("You:", command)
        return command

    except sr.UnknownValueError:
        speak("Sorry, I did not understand.")
        return ""

    except sr.RequestError:
        speak("Speech recognition service is unavailable.")
        return ""


# ================= ML INTENT PREDICTION =================

def predict_intent(text):
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=MAX_LEN, padding="post")

    prediction = model.predict(padded, verbose=0)
    confidence = np.max(prediction)
    tag = label_encoder.inverse_transform([np.argmax(prediction)])[0]

    return tag, confidence


def get_response(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "I am not sure how to respond."


# ================= FEATURES =================

def tell_time():
    current_time = datetime.datetime.now().strftime("%I:%M %p")
    speak(f"The current time is {current_time}")


def tell_date():
    today = datetime.datetime.now().strftime("%d %B %Y")
    speak(f"Today's date is {today}")


def open_youtube():
    speak("Opening YouTube.")
    webbrowser.open("https://www.youtube.com")


def open_google():
    speak("Opening Google.")
    webbrowser.open("https://www.google.com")


def open_notepad():
    speak("Opening Notepad.")
    subprocess.Popen("notepad.exe")


def open_calculator():
    speak("Opening Calculator.")
    subprocess.Popen("calc.exe")


def google_search():
    speak("What should I search on Google?")
    query = listen()

    if query:
        speak(f"Searching Google for {query}")
        webbrowser.open(f"https://www.google.com/search?q={query}")


def youtube_search():
    speak("What should I search on YouTube?")
    query = listen()

    if query:
        speak(f"Searching YouTube for {query}")
        webbrowser.open(f"https://www.youtube.com/results?search_query={query}")


def wikipedia_search(command):
    try:
        query = command.replace("wikipedia", "")
        query = query.replace("tell me about", "")
        query = query.replace("who is", "")
        query = query.replace("what is", "")
        query = query.strip()

        if query == "":
            speak("What should I search on Wikipedia?")
            query = listen()

        result = wikipedia.summary(query, sentences=2)
        speak(result)

    except Exception:
        speak("Sorry, I could not find information on Wikipedia.")


def take_screenshot():
    filename = datetime.datetime.now().strftime("screenshot_%Y%m%d_%H%M%S.png")
    screenshot = pyautogui.screenshot()
    screenshot.save(filename)
    speak(f"Screenshot saved as {filename}")


def volume_up():
    pyautogui.press("volumeup")
    speak("Volume increased.")


def volume_down():
    pyautogui.press("volumedown")
    speak("Volume decreased.")


def mute_volume():
    pyautogui.press("volumemute")
    speak("Volume muted.")


def shutdown_system():
    speak("System will shut down.")
    os.system("shutdown /s /t 5")


def restart_system():
    speak("System will restart.")
    os.system("shutdown /r /t 5")


def lock_system():
    speak("Locking the system.")
    os.system("rundll32.exe user32.dll,LockWorkStation")


# ================= COMMAND HANDLER =================

def handle_command(command):
    tag, confidence = predict_intent(command)

    print("Predicted Intent:", tag)
    print("Confidence:", confidence)

    if confidence < 0.60:
        speak("I am not sure about this command.")
        return

    if tag == "greeting":
        speak(get_response(tag))

    elif tag == "goodbye":
        speak(get_response(tag))
        exit()

    elif tag == "thanks":
        speak(get_response(tag))

    elif tag == "name":
        speak(get_response(tag))

    elif tag == "time":
        tell_time()

    elif tag == "date":
        tell_date()

    elif tag == "open_youtube":
        open_youtube()

    elif tag == "open_google":
        open_google()

    elif tag == "open_notepad":
        open_notepad()

    elif tag == "open_calculator":
        open_calculator()

    elif tag == "search_google":
        google_search()

    elif tag == "search_youtube":
        youtube_search()

    elif tag == "wikipedia":
        wikipedia_search(command)

    elif tag == "screenshot":
        take_screenshot()

    elif tag == "volume_up":
        volume_up()

    elif tag == "volume_down":
        volume_down()

    elif tag == "mute":
        mute_volume()

    elif tag == "system_shutdown":
        shutdown_system()

    elif tag == "system_restart":
        restart_system()

    elif tag == "system_lock":
        lock_system()

    else:
        speak("This feature is not available yet.")


# ================= MAIN PROGRAM =================

def wish_user():
    hour = datetime.datetime.now().hour

    if 5 <= hour < 12:
        speak("Good morning. I am Jarvis.")
    elif 12 <= hour < 18:
        speak("Good afternoon. I am Jarvis.")
    else:
        speak("Good evening. I am Jarvis.")

    speak("How can I help you?")


if __name__ == "__main__":
    wish_user()

    while True:
        command = listen()

        if command:
            handle_command(command)
