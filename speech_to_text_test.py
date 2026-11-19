
from src.utils.speech_to_text import SpeechToText

speech = SpeechToText()

print("SIGNBRIDGE AI - SPEECH TO TEXT")
print("Press Ctrl+C to stop.")

try:
    while True:
        text = speech.listen()

        if text:
            print("Recognized Text:", text)

except KeyboardInterrupt:
    print("\nSpeech-to-Text stopped successfully!")
