
document.addEventListener("DOMContentLoaded", () => {

    const startButton = document.getElementById("start-speaking");
    const speechOutput = document.getElementById("speech-output");
    const speechStatus = document.getElementById("speech-status");
    const addButton = document.getElementById("add-speech-to-sentence");

    if (!startButton) return;

    let recognizedText = "";

    // Start speech recognition
    startButton.addEventListener("click", async () => {

        startButton.disabled = true;
        startButton.textContent = "Listening...";

        speechStatus.textContent =
            "Listening through your MacBook microphone. Please speak.";

        speechOutput.textContent = "Listening...";

        try {

            const response = await fetch("/api/speech-to-text", {
                method: "POST"
            });

            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error(data.error || "Speech recognition failed.");
            }

            recognizedText = data.text;

            speechOutput.textContent = recognizedText;

            speechStatus.textContent =
                "Speech successfully converted into text!";

        } catch (error) {

            speechOutput.textContent = "No speech recognized.";

            speechStatus.textContent = error.message;

        } finally {

            startButton.disabled = false;
            startButton.textContent = "🎤 Start Speaking";

        }

    });

    // Add recognized speech to sentence builder
    addButton.addEventListener("click", () => {

        if (!recognizedText.trim()) {
            speechStatus.textContent =
                "Please recognize speech first.";
            return;
        }

        window.dispatchEvent(
            new CustomEvent("signbridge:add-text", {
                detail: { text: recognizedText }
            })
        );

        speechStatus.textContent =
            "Speech added to Sentence Builder!";

    });

});
