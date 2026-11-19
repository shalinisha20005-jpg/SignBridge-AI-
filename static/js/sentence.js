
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

    function updateSentence(message) {
        sentenceOutput.textContent =
            sentence || "Your sentence will appear here...";

        sentenceStatus.textContent = message;
    }

    function getConfidence(element) {
        if (!element) return 0;

        const match = element.textContent.match(/(\d+(?:\.\d+)?)\s*%/);

        return match ? Number(match[1]) : 0;
    }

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

    function addSign(sign) {
        if (!sign) return;

        sentence += sign;
        updateSentence("Added " + sign + " to your sentence.");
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

    // Automatic sentence generation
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

    function startAutoBuild() {
        autoMode = true;
        previousCandidate = "";
        stableCount = 0;
        lastAddedSign = "";

        autoButton.textContent = "Stop Auto Build";
        sentenceStatus.textContent =
            "Automatic mode ON. Show one sign steadily, then briefly remove your hand before the next sign.";

        checkTimer = window.setInterval(checkAutomaticSign, 150);
    }

    function stopAutoBuild() {
        autoMode = false;

        if (checkTimer) {
            window.clearInterval(checkTimer);
            checkTimer = null;
        }

        autoButton.textContent = "Start Auto Build";
        sentenceStatus.textContent = "Automatic mode stopped.";
    }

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
    spaceButton.addEventListener("click", () => {
        if (sentence && !sentence.endsWith(" ")) {
            sentence += " ";
            updateSentence("Space added.");
        }
    });

    // Delete last character
    deleteButton.addEventListener("click", () => {
        sentence = sentence.slice(0, -1);
        updateSentence("Last character deleted.");
    });

    // Clear sentence
    clearButton.addEventListener("click", () => {
        sentence = "";
        updateSentence("Sentence cleared.");
    });

    // Text-to-speech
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

        sentenceStatus.textContent = "Speaking your sentence...";
    });
    // Receive recognized speech and add it to the sentence
window.addEventListener("signbridge:add-text", (event) => {

    const spokenText = event.detail.text;

    if (!spokenText || !spokenText.trim()) {
        return;
    }

    if (sentence && !sentence.endsWith(" ")) {
        sentence += " ";
    }

    sentence += spokenText.trim();

    updateSentence("Speech added to your sentence successfully!");

});

    updateSentence("Ready to build your sentence.");

    window.addEventListener("beforeunload", stopAutoBuild);
});
