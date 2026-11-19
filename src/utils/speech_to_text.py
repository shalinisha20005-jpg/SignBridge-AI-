
import speech_recognition as sr


class SpeechToText:

    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8

    def listen(self):
        try:
            with sr.Microphone() as source:

                print("\nAdjusting microphone...")
                self.recognizer.adjust_for_ambient_noise(
                    source, duration=1
                )

                print("Listening... Speak clearly!")

                audio = self.recognizer.listen(
                    source,
                    timeout=8,
                    phrase_time_limit=8
                )

                print("Recognizing speech...")

                text = self.recognizer.recognize_google(
                    audio,
                    language="en-IN"
                )

                print("Recognized:", text)
                return text

        except sr.WaitTimeoutError:
            print("No speech detected.")

        except sr.UnknownValueError:
            print("Speech not understood. Try again.")

        except sr.RequestError as error:
            print("Recognition service error:", error)

        except OSError as error:
            print("Microphone error:", error)

        return ""
