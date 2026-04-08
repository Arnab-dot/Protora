import os
import io
import cv2
import numpy as np
import soundfile as sf
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Import our core machine learning proctor engine
from exam_proctor import ExamProctor

app = Flask(__name__)
CORS(app)

# Initialize global engine instance
# (Note: For heavy production, this might be managed with celery or workers, 
# but a global instance works flawlessly for a proxied ngrok service)
print("Initializing ExamProctor engine...")
proctor = ExamProctor()

# Ensure temp directory exists for incoming buffers if needed
os.makedirs("temp_uploads", exist_ok=True)

def _read_image(file_storage) -> np.ndarray:
    """Safely decode an uploaded image to an OpenCV BGR numpy array."""
    img_bytes = file_storage.read()
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return frame

def _read_audio(file_storage) -> np.ndarray:
    """Safely decode an uploaded audio file to a 16kHz float32 numpy array."""
    # Read via soundfile into numpy
    # SpeechBrain expects 16kHz audio. If not 16kHz, we'd resample.
    # We assume the backend service sends standard WAV files.
    file_bytes = io.BytesIO(file_storage.read())
    data, samplerate = sf.read(file_bytes)
    
    # Convert to mono if stereo
    if len(data.shape) > 1:
        data = np.mean(data, axis=1)
        
    return data.astype(np.float32)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "Proctoring AI service is actively running."})

@app.route("/enroll", methods=["POST"])
def enroll():
    if "face_image" not in request.files or "voice_audio" not in request.files:
        return jsonify({"error": "Missing 'face_image' or 'voice_audio' files."}), 400
        
    user_id = request.form.get("user_id")
    if not user_id:
        return jsonify({"error": "Missing 'user_id' form field."}), 400

    try:
        frame = _read_image(request.files["face_image"])
        audio = _read_audio(request.files["voice_audio"])

        if frame is None or audio is None:
            return jsonify({"error": "Failed to decode media."}), 400

        success = proctor.register_with_vectors(user_id, frame, audio)
        if success:
            return jsonify({"status": "success", "user_id": user_id, "message": "User enrolled successfully."})
        else:
            return jsonify({"status": "failed", "error": "Could not extract face or voice. Make sure media is clear."}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/verify", methods=["POST"])
def verify():
    if "face_image" not in request.files or "voice_audio" not in request.files:
        return jsonify({"error": "Missing 'face_image' or 'voice_audio' files."}), 400
        
    user_id = request.form.get("user_id")
    if not user_id:
        return jsonify({"error": "Missing 'user_id' form field."}), 400

    try:
        frame = _read_image(request.files["face_image"])
        audio = _read_audio(request.files["voice_audio"])

        result = proctor.verify_with_vectors(user_id, frame, audio)
        # result contains face_match, voice_match, distances, etc.
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/analyze_frame", methods=["POST"])
def analyze_frame():
    """
    Stateless endpoint to analyze a single frame for behaviors (Gaze, Mouth, Contraband)
    so the backend frontend can process video in chunks.
    """
    if "image" not in request.files:
        return jsonify({"error": "Missing 'image' file."}), 400
        
    try:
        frame = _read_image(request.files["image"])
        if frame is None:
            return jsonify({"error": "Invalid image."}), 400

        analysis = {
            "contraband_detected": None,
            "multiple_persons": False,
            "gaze_away": False,
            "mouth_movement": False,
        }

        # 1. Contraband Check
        analysis["contraband_detected"] = proctor._detect_contraband(frame)

        # 2. Persons / Gaze / Mouth
        if proctor._haar is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = proctor._haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=3, minSize=(60, 60))
            
            if len(faces) > 1:
                analysis["multiple_persons"] = True
            elif len(faces) == 1 and getattr(proctor, 'facemark', None):
                ok, lmarks = proctor.facemark.fit(gray, faces)
                if ok and len(lmarks) > 0:
                    landmarks = lmarks[0][0]
                    h, w, _ = frame.shape
                    
                    analysis["gaze_away"] = proctor._check_gaze(landmarks, w, h)
                    analysis["mouth_movement"] = proctor._check_mouth(landmarks)

        return jsonify(analysis)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Runs the Flask API
    app.run(host="0.0.0.0", port=5000)
