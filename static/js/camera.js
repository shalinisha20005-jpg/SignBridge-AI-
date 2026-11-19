
document.addEventListener("DOMContentLoaded", () => {

  const video = document.getElementById("camera");
  if (!video) return;

  const canvas = document.getElementById("capture");
  const startButton = document.getElementById("start-camera");
  const stopButton = document.getElementById("stop-camera");
  const status = document.getElementById("camera-status");

  // ANN prediction
  const prediction = document.getElementById("prediction");
  const confidence = document.getElementById("confidence");

  // Dynamic LSTM prediction
  const dynamicPrediction = document.getElementById("dynamic-prediction");
  const dynamicConfidence = document.getElementById("dynamic-confidence");
  const sequenceProgress = document.getElementById("sequence-progress");

  // Phrase LSTM prediction
  const phrasePrediction = document.getElementById("phrase-prediction");
  const phraseConfidence = document.getElementById("phrase-confidence");
  const phraseProgress = document.getElementById("phrase-progress");

  let stream = null;
let timer = null;
let busy = false;

// Automatic phrase-to-sentence settings
let candidatePhrase = "";
let stablePhraseCount = 0;
let lastEmittedPhrase = "";

const PHRASE_CONFIDENCE_THRESHOLD = 85;
const REQUIRED_STABLE_FRAMES = 5;
function handleAutomaticPhrase(data) {
    const phrase = data.phrase_prediction;
    const confidence = Number(data.phrase_confidence || 0);

    if (
        !phrase ||
        phrase === "Waiting for sign..." ||
        phrase === "No phrase detected" ||
        phrase === "Collecting frames..." ||
        confidence < PHRASE_CONFIDENCE_THRESHOLD
    ) {
        candidatePhrase = "";
        stablePhraseCount = 0;
        return;
    }

    if (phrase === lastEmittedPhrase) {
        return;
    }

    if (phrase === candidatePhrase) {
        stablePhraseCount++;
    } else {
        candidatePhrase = phrase;
        stablePhraseCount = 1;
    }

    if (stablePhraseCount >= REQUIRED_STABLE_FRAMES) {
        window.dispatchEvent(
            new CustomEvent("signbridge:add-text", {
                detail: {
                    text: phrase.replaceAll("_", " ")
                }
            })
        );

        lastEmittedPhrase = phrase;
        candidatePhrase = "";
        stablePhraseCount = 0;

        console.log("Phrase added automatically:", phrase);
    }
}

  async function predictFrame() {

    if (!stream || busy || video.readyState < 2) return;

    busy = true;

    try {

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      const context = canvas.getContext("2d");

      context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
      );

      const image = canvas.toDataURL("image/jpeg", 0.75);

      const response = await fetch("/api/predict", {

        method: "POST",

        headers: {
          "Content-Type": "application/json"
        },

        body: JSON.stringify({ image })

      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Prediction failed");
      }

      // ----------------------------------
      // ANN: ALPHABET PREDICTION
      // ----------------------------------

      if (prediction) {
        prediction.textContent =
          data.static_prediction || "—";
      }

      if (confidence) {
        confidence.textContent =
          `ANN Confidence: ${Number(data.static_confidence || 0).toFixed(1)}%`;
      }

      // ----------------------------------
      // LSTM: DYNAMIC SIGN PREDICTION
      // ----------------------------------

      if (dynamicPrediction) {
        dynamicPrediction.textContent =
          data.dynamic_prediction || "—";
      }

      if (dynamicConfidence) {
        dynamicConfidence.textContent =
          `LSTM Confidence: ${Number(data.dynamic_confidence || 0).toFixed(1)}%`;
      }

      if (sequenceProgress) {
        sequenceProgress.textContent =
          `Sequence: ${data.sequence_frames || 0}/30 frames`;
      }

      // ----------------------------------
      // LSTM: PHRASE RECOGNITION
      // ----------------------------------

      if (phrasePrediction) {
        phrasePrediction.textContent =
          data.phrase_prediction || "Waiting for sign...";
      }

      if (phraseConfidence) {
        phraseConfidence.textContent =
          `Phrase Confidence: ${Number(data.phrase_confidence || 0).toFixed(1)}%`;
      }

      if (phraseProgress) {
        phraseProgress.textContent =
          `Phrase Sequence: ${data.phrase_frames || 0}/30 frames`;
      }
      handleAutomaticPhrase(data);

      // ----------------------------------
      // CAMERA STATUS
      // ----------------------------------

      status.textContent = data.hand_detected
        ? "Camera connected. All three AI models are processing."
        : "No hand detected. Show your hand clearly.";

    } catch (error) {

      status.textContent =
        `Prediction error: ${error.message}`;

      console.error("Prediction error:", error);

    } finally {

      busy = false;

    }
  }

  // ----------------------------------
  // START CAMERA
  // ----------------------------------

  startButton.addEventListener("click", async () => {

    try {

      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
        audio: false
      });

      video.srcObject = stream;

      await video.play();

      // Reset previous sequences
      await fetch("/api/reset-sequence", {
        method: "POST"
      });

      startButton.disabled = true;
      stopButton.disabled = false;

      status.textContent =
        "Camera connected. Detecting gestures...";

      timer = window.setInterval(predictFrame, 100);

    } catch (error) {

      status.textContent =
        `Could not start camera: ${error.name} — ${error.message}`;

      console.error("Camera error:", error);

    }

  });

  // ----------------------------------
  // STOP CAMERA
  // ----------------------------------

  async function stopCamera() {

    if (timer) {
      window.clearInterval(timer);
    }

    timer = null;

    if (stream) {
      stream.getTracks().forEach(track => track.stop());
    }

    stream = null;
    video.srcObject = null;
    candidatePhrase = "";
stablePhraseCount = 0;
lastEmittedPhrase = "";

    startButton.disabled = false;
    stopButton.disabled = true;

    if (prediction) prediction.textContent = "—";
    if (confidence) confidence.textContent = "ANN Confidence: 0%";

    if (dynamicPrediction) dynamicPrediction.textContent = "—";
    if (dynamicConfidence) dynamicConfidence.textContent = "LSTM Confidence: 0%";

    if (sequenceProgress) {
      sequenceProgress.textContent = "Sequence: 0/30 frames";
    }

    if (phrasePrediction) {
      phrasePrediction.textContent = "Waiting for sign...";
    }

    if (phraseConfidence) {
      phraseConfidence.textContent = "Phrase Confidence: 0%";
    }

    if (phraseProgress) {
      phraseProgress.textContent = "Phrase Sequence: 0/30 frames";
    }

    status.textContent = "Camera stopped.";

    try {

      await fetch("/api/reset-sequence", {
        method: "POST"
      });

    } catch (error) {

      console.error("Could not reset sequences:", error);

    }
  }

  stopButton.addEventListener("click", stopCamera);

  window.addEventListener("beforeunload", stopCamera);

});
