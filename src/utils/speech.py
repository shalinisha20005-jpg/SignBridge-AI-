
import pyttsx3

class SpeechEngine:

    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", 150)
        self.engine.setProperty("volume", 1.0)

    def speak(self, text):
        if text.strip():
            self.engine.say(text)
            self.engine.runAndWait()

    def stop(self):
        self.engine.stop()
