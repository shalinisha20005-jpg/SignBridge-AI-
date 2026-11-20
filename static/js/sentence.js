
document.addEventListener("DOMContentLoaded", () => {
    const sentenceOutput = document.getElementById("sentence-output");
    const sentenceStatus = document.getElementById("sentence-status");

    const addButton = document.getElementById("add-sign");
    const autoButton = document.getElementById("auto-build");
    const spaceButton = document.getElementById("add-space");
    const deleteButton = document.getElementById("delete-letter");
    const clearButton = document.getElementById("clear-sentence");
    const speakButton = document.getElementById("speak-sentence");

    const staticPrediction = document.getElementById("prediction");
    const staticConfidence = document.getElementById("confidence");

    const dynamicPrediction = document.getElementById("dynamic-prediction");
    const dynamicConfidence = document.getElementById("dynamic-confidence");

    if (!sentenceOutput || !addButton) return;

    let sentence = "";
    let autoMode = false;
    let checkTimer = null;
    let previousCandidate = "";
    let stableCount = 0;
    let lastAddedSign = "";

    const CONFIDENCE_THRESHOLD = 80;
    const STABLE_COUNT_REQUIRED = 5;

    // Update the Sentence Builder UI
    function updateSentence(message) {
        sentenceOutput.textContent =
            sentence || "Your sentence will appear here...";

        if (sentenceStatus) {
            sentenceStatus.textContent = message;
        }
    }

    // Get prediction confidence
    function getConfidence(element) {
        if (!element) return 0;

        const match = element.textContent.match(/(\d+(?:\.\d+)?)\s*%/);

        return match ? Number(match[1]) : 0;
    }

    // Get the currently recognized alphabet or dynamic sign
    function getCurrentSign() {
        const staticSign = staticPrediction?.textContent.trim();
        const dynamicSign = dynamicPrediction?.textContent.trim();

        const staticScore = getConfidence(staticConfidence);
        const dynamicScore = getConfidence(dynamicConfidence);

        if (
            ["J", "Z"].includes(dynamicSign) &&
            dynamicScore >= CONFIDENCE_THRESHOLD
        ) {
            return dynamicSign;
        }

        if (
            /^[A-Z]$/.test(staticSign) &&
            staticScore >= CONFIDENCE_THRESHOLD
        ) {
            return staticSign;
        }

        return "";
    }

    // Add a recognized alphabet
    function addSign(sign) {
        if (!sign) return;

        sentence += sign;
        updateSentence("Added " + sign + " to your sentence.");
    }

    // Add recognized text intelligently
    function addRecognizedText(text) {
        if (!text || !text.trim()) return;

        let cleanedText = text
            .trim()
            .replace(/_/g, " ")
            .replace(/\s+/g, " ");

        // Capitalize the first letter
        cleanedText =
            cleanedText.charAt(0).toUpperCase() +
            cleanedText.slice(1).toLowerCase();

        // Add spacing between existing sentence and recognized phrase
        if (sentence && !sentence.endsWith(" ")) {
            sentence += " ";
        }

        sentence += cleanedText;

        updateSentence("Recognized phrase added successfully.");
    }

    // Manual sign addition
    addButton.addEventListener("click", () => {
        const sign = getCurrentSign();

        if (!sign) {
            sentenceStatus.textContent =
                "No confident sign detected. Show your hand clearly.";
            return;
        }

        addSign(sign);
    });

    // Automatic alphabet recognition
    function checkAutomaticSign() {
        if (!autoMode) return;

        const currentSign = getCurrentSign();

        if (!currentSign) {
            previousCandidate = "";
            stableCount = 0;
            lastAddedSign = "";
            return;
        }

        if (currentSign === previousCandidate) {
            stableCount++;
        } else {
            previousCandidate = currentSign;
            stableCount = 1;
        }

        if (
            stableCount >= STABLE_COUNT_REQUIRED &&
            currentSign !== lastAddedSign
        ) {
            addSign(currentSign);
            lastAddedSign = currentSign;
        }
    }

    // Start automatic sentence building
    function startAutoBuild() {
        autoMode = true;
        previousCandidate = "";
        stableCount = 0;
        lastAddedSign = "";

        autoButton.textContent = "Stop Auto Build";

        sentenceStatus.textContent =
            "Automatic mode ON. Show one sign steadily, then briefly remove your hand before the next sign.";

        checkTimer = window.setInterval(
            checkAutomaticSign,
            150
        );
    }

    // Stop automatic sentence building
    function stopAutoBuild() {
        autoMode = false;

        if (checkTimer) {
            window.clearInterval(checkTimer);
            checkTimer = null;
        }

        if (autoButton) {
            autoButton.textContent = "Start Auto Build";
        }

        sentenceStatus.textContent =
            "Automatic mode stopped.";
    }

    // Auto Build button
    if (autoButton) {
        autoButton.addEventListener("click", () => {
            if (autoMode) {
                stopAutoBuild();
            } else {
                startAutoBuild();
            }
        });
    }

    // Add space
    if (spaceButton) {
        spaceButton.addEventListener("click", () => {
            if (sentence && !sentence.endsWith(" ")) {
                sentence += " ";
                updateSentence("Space added.");
            }
        });
    }

    // Delete last character
    if (deleteButton) {
        deleteButton.addEventListener("click", () => {
            sentence = sentence.slice(0, -1);
            updateSentence("Last character deleted.");
        });
    }

    // Clear sentence
    if (clearButton) {
        clearButton.addEventListener("click", () => {
            sentence = "";
            updateSentence("Sentence cleared.");

            previousCandidate = "";
            stableCount = 0;
            lastAddedSign = "";
        });
    }

    // Text-to-speech
    if (speakButton) {
        speakButton.addEventListener("click", () => {
            if (!sentence.trim()) {
                sentenceStatus.textContent =
                    "Please build a sentence first.";
                return;
            }

            if (!("speechSynthesis" in window)) {
                sentenceStatus.textContent =
                    "Speech output is not supported in this browser.";
                return;
            }

            window.speechSynthesis.cancel();

            const speech = new SpeechSynthesisUtterance(sentence);

            speech.lang = "en-IN";
            speech.rate = 0.9;

            window.speechSynthesis.speak(speech);

            sentenceStatus.textContent =
                "Speaking your sentence...";
        });
    }

    // Receive recognized phrases from Phrase Recognition
    window.addEventListener("signbridge:add-text", (event) => {
        const recognizedText = event.detail?.text;

        if (!recognizedText) return;

        addRecognizedText(recognizedText);
    });

    // Initialize
    updateSentence("Ready to build your sentence.");

    // Clean up timer
    window.addEventListener("beforeunload", stopAutoBuild);
});
