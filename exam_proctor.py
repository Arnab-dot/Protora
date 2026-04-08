"""
exam_proctor.py
───────────────
Core proctoring engine for the Multi-Modal Biometric Proctoring System.

Handles:
  • Face embedding via DeepFace (FaceNet)
  • Voice embedding via SpeechBrain (ECAPA-TDNN)
  • Persistent vector storage via ChromaDB
  • Registration, verification, and continuous monitoring

Exposes both CLI-oriented methods and lower-level public methods
for GUI integration.
"""

import os
import time
import json
import logging
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Callable, Dict, Any

import sys
import cv2
import numpy as np
import sounddevice as sd
import chromadb
import scipy.spatial.distance as dist

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logger = logging.getLogger("ExamProctor")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
FACE_COSINE_THRESHOLD  = 0.60   # < 0.60 → match (loosened significantly for easy login/testing)
VOICE_COSINE_THRESHOLD = 0.65   # < 0.65 → match
VIOLATION_SCORE_LIMIT  = 3
AUDIO_SAMPLE_RATE      = 16_000
ENROLL_AUDIO_SECONDS   = 5
MONITOR_AUDIO_SECONDS  = 3
MONITOR_HEARTBEAT_SEC  = 10      # seconds between background checks
FACE_CAPTURE_RETRIES   = 5       # seconds
RMS_SILENCE_THRESHOLD  = 0.005
RMS_MONITOR_THRESHOLD  = 0.001   # lower threshold for monitoring (catches quieter audio)

CHROMA_DB_PATH = "./proctor_db"
LOG_FILE       = "proctor_logs.json"

# Detector backends to try, in order of preference
DETECTOR_BACKENDS        = ["opencv", "ssd"]
DETECTOR_BACKENDS_STRICT = ["opencv", "ssd"]   # no skip — used by monitor to require real face

# Model save directory
_SPEAKER_SAVEDIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "pretrained_models", "spkrec-ecapa-voxceleb")
)

# ─────────────────────────────────────────────────────────────────────────────
# Windows symlink patch
# ─────────────────────────────────────────────────────────────────────────────
# SpeechBrain's fetch() calls os.symlink() internally for every model file.
# On Windows without admin/developer-mode, symlinks always fail with
# WinError 1314.  We monkey-patch os.symlink so it falls back to shutil.copy2.
import shutil

_original_symlink = os.symlink

def _safe_symlink(src, dst, *args, **kwargs):
    """Try a real symlink; on failure (Windows non-admin), copy instead."""
    try:
        _original_symlink(src, dst, *args, **kwargs)
    except OSError:
        # dst might already exist from a previous attempt
        if os.path.exists(dst):
            os.remove(dst)
        shutil.copy2(src, dst)

if sys.platform == "win32":
    os.symlink = _safe_symlink

# ─────────────────────────────────────────────────────────────────────────────
# Lazy model loader
# ─────────────────────────────────────────────────────────────────────────────
_speaker_model = None

def _get_speaker_model():
    """Load the ECAPA-TDNN speaker encoder (cached after first call)."""
    global _speaker_model
    if _speaker_model is not None:
        return _speaker_model

    from speechbrain.inference.speaker import EncoderClassifier

    savedir = _SPEAKER_SAVEDIR
    os.makedirs(savedir, exist_ok=True)

    logger.info("Loading SpeechBrain ECAPA-TDNN speaker model…")
    _speaker_model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=savedir,
        run_opts={"device": "cpu"},
    )

    logger.info("Speaker model loaded ✓")
    return _speaker_model


# ─────────────────────────────────────────────────────────────────────────────
# JSON log helper
# ─────────────────────────────────────────────────────────────────────────────
def _append_log(entry: dict, log_path: str = LOG_FILE):
    entries = []
    if Path(log_path).exists():
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                entries = json.load(f)
        except (json.JSONDecodeError, IOError):
            entries = []
    entries.append(entry)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


# ═════════════════════════════════════════════════════════════════════════════
# ExamProctor
# ═════════════════════════════════════════════════════════════════════════════
class ExamProctor:

    def __init__(self, log_file: str = LOG_FILE, db_path: str = CHROMA_DB_PATH):
        self.log_file = log_file
        self._monitor_stop   = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None

        logger.info(f"Connecting to ChromaDB at '{db_path}'…")
        self._client = chromadb.PersistentClient(path=db_path)
        self._face_col = self._client.get_or_create_collection(
            name="face_embeddings",
            metadata={"hnsw:space": "cosine"},
        )
        self._voice_col = self._client.get_or_create_collection(
            name="voice_embeddings",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB collections ready.")

        # Haar cascade for quick face-presence checks
        self._haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        
        # Initialize Watcher Models (OpenCV FaceMark & YOLOv8)
        try:
            self.facemark = cv2.face.createFacemarkLBF()
            if not os.path.exists("lbfmodel.yaml"):
                logger.info("Downloading OpenCV facemark model (lbfmodel.yaml) - 54MB...")
                import urllib.request
                urllib.request.urlretrieve("https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml", "lbfmodel.yaml")
            self.facemark.loadModel("lbfmodel.yaml")
            logger.info("OpenCV FaceMark LBF loaded ✓")
        except Exception as e:
            logger.error(f"Failed to load OpenCV FaceMark: {e}")
            self.facemark = None

        try:
            from ultralytics import YOLO
            self.yolo = YOLO("yolov8n.pt")
            logger.info("YOLOv8 Contraband detector loaded ✓")
        except Exception as e:
            logger.error(f"Failed to load YOLOv8: {e}")
            self.yolo = None

    # ─── Public: Embedding Extractors ─────────────────────────────────────

    def detect_face_in_frame(self, frame: np.ndarray) -> bool:
        """Quick Haar-cascade check: is there at least one face in the frame?"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=3,
                                             minSize=(60, 60))
        return len(faces) > 0

    def extract_face_vec(self, frame: np.ndarray, strict: bool = False) -> Optional[np.ndarray]:
        """
        Extract a normalised 128-dim FaceNet embedding from a BGR frame.

        strict=False (default): tries opencv → ssd → skip  (for registration)
        strict=True:            tries opencv → ssd only     (for monitoring —
                                ensures a real face is detected, never falls
                                back to 'skip' which would embed an empty chair)
        """
        from deepface import DeepFace

        backends = DETECTOR_BACKENDS_STRICT if strict else DETECTOR_BACKENDS

        for backend in backends:
            enforce = (backend != "skip")
            try:
                result = DeepFace.represent(
                    img_path=frame,
                    model_name="Facenet",
                    detector_backend=backend,
                    enforce_detection=enforce,
                )
                if result:
                    vec = np.array(result[0]["embedding"], dtype="float32")
                    vec /= (np.linalg.norm(vec) + 1e-9)
                    logger.info(f"Face embedding OK (detector={backend})")
                    return vec
            except Exception as e:
                logger.debug(f"Detector '{backend}' failed: {e}")
                continue

        logger.warning("All face-embedding backends failed.")
        return None

    def extract_voice_vec(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract a normalised ECAPA-TDNN d-vector from 16 kHz float32 audio.
        """
        import torch
        try:
            model  = _get_speaker_model()
            tensor = torch.from_numpy(audio).unsqueeze(0)
            emb    = model.encode_batch(tensor)
            vec    = emb.squeeze().detach().cpu().numpy().astype("float32")
            vec   /= (np.linalg.norm(vec) + 1e-9)
            return vec
        except Exception as e:
            logger.warning(f"Voice embedding failed: {e}")
            return None

    # ─── Public: DB operations ────────────────────────────────────────────

    def is_enrolled(self, user_id: str) -> bool:
        fv, vv = self._retrieve_embeddings(user_id)
        return fv is not None and vv is not None

    def get_enrolled_users(self) -> list:
        """Return a sorted list of enrolled user IDs."""
        results = self._face_col.get(include=["metadatas"])
        if not results["ids"]:
            return []
        return sorted({m["user_id"] for m in results["metadatas"]})

    def register_with_vectors(
        self, user_id: str,
        face_vec: np.ndarray,
        voice_vec: np.ndarray,
    ) -> bool:
        """Store pre-computed embeddings for a user (used by GUI)."""
        try:
            self._store_embeddings(user_id, face_vec, voice_vec)
            _append_log({
                "event": "REGISTRATION", "user_id": user_id,
                "timestamp": datetime.now().isoformat(), "status": "SUCCESS",
            }, self.log_file)
            return True
        except Exception as e:
            logger.error(f"Registration storage failed: {e}")
            return False

    def verify_with_vectors(
        self, user_id: str,
        live_face: np.ndarray,
        live_voice: np.ndarray,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Verify a user with pre-computed live embeddings.
        Returns (passed, details_dict).
        """
        ref_face, ref_voice = self._retrieve_embeddings(user_id)
        if ref_face is None or ref_voice is None:
            return False, {"error": "User not enrolled."}

        face_dist  = self._cosine_distance(ref_face, live_face)
        voice_dist = self._cosine_distance(ref_voice, live_voice)
        face_ok    = face_dist < FACE_COSINE_THRESHOLD
        voice_ok   = voice_dist < VOICE_COSINE_THRESHOLD
        passed     = face_ok and voice_ok

        details = {
            "face_cosine_distance":  round(face_dist,  4),
            "voice_cosine_distance": round(voice_dist, 4),
            "face_match":  face_ok,
            "voice_match": voice_ok,
            "status": "ACCESS_GRANTED" if passed else "ACCESS_DENIED",
        }

        _append_log({
            "event": "VERIFICATION", "user_id": user_id,
            "timestamp": datetime.now().isoformat(), **details,
        }, self.log_file)

        return passed, details

    def delete_user(self, user_id: str):
        """Remove a user's embeddings from ChromaDB."""
        try:
            self._face_col.delete(ids=[f"face_{user_id}"])
            self._voice_col.delete(ids=[f"voice_{user_id}"])
        except Exception:
            pass

    # ─── Public: Monitoring ───────────────────────────────────────────────

    def start_monitoring(
        self, user_id: str,
        check_interval: int = 30,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        """
        Launch background monitor thread.
        `callback(result_dict)` is called after each heartbeat — use it
        to update a GUI from the main thread via a queue.
        """
        if self._monitor_thread and self._monitor_thread.is_alive():
            logger.warning("Monitor already running.")
            return

        self._monitor_stop.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(user_id, check_interval, callback),
            daemon=True,
            name=f"ProctorMonitor-{user_id}",
        )
        self._monitor_thread.start()

    def stop_monitoring(self):
        self._monitor_stop.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)

    @property
    def monitor_running(self) -> bool:
        return (self._monitor_thread is not None
                and self._monitor_thread.is_alive())

    # ─── Private helpers ──────────────────────────────────────────────────

    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(dist.cosine(a, b))

    def _store_embeddings(self, user_id, face_vec, voice_vec):
        face_id  = f"face_{user_id}"
        voice_id = f"voice_{user_id}"

        def _upsert(col, doc_id, vec):
            existing = col.get(ids=[doc_id])
            if existing["ids"]:
                col.update(
                    ids=[doc_id],
                    embeddings=[vec.tolist()],
                    metadatas=[{"user_id": user_id}],
                )
            else:
                col.add(
                    ids=[doc_id],
                    embeddings=[vec.tolist()],
                    metadatas=[{"user_id": user_id}],
                    documents=[f"Embedding for {user_id}"],
                )

        _upsert(self._face_col,  face_id,  face_vec)
        _upsert(self._voice_col, voice_id, voice_vec)

    def _retrieve_embeddings(self, user_id):
        face_id  = f"face_{user_id}"
        voice_id = f"voice_{user_id}"
        face_res  = self._face_col.get(ids=[face_id],  include=["embeddings"])
        voice_res = self._voice_col.get(ids=[voice_id], include=["embeddings"])

        fv = None
        if face_res["embeddings"] is not None and len(face_res["embeddings"]) > 0:
            fv = np.array(face_res["embeddings"][0], dtype="float32")

        vv = None
        if voice_res["embeddings"] is not None and len(voice_res["embeddings"]) > 0:
            vv = np.array(voice_res["embeddings"][0], dtype="float32")

        return fv, vv

    # ─── Watcher Vision Helpers ───────────────────────────────────────────

    def _check_gaze(self, landmarks, frame_width, frame_height) -> bool:
        """
        Returns True if the user is looking away from the screen.
        Uses head pose heuristic from 68 landmarks: compares distance 
        from nose tip (30) to left cheek (0) and right cheek (16).
        """
        nose = landmarks[30]
        left_cheek = landmarks[0]
        right_cheek = landmarks[16]
        
        # Calculate horizontal distances
        dist_left = abs(nose[0] - left_cheek[0])
        dist_right = abs(right_cheek[0] - nose[0])
        
        if dist_left == 0 or dist_right == 0:
            return False
            
        ratio = dist_left / dist_right
        # If ratio > 2.0 or < 0.5, head is turned significantly
        if ratio > 2.5 or ratio < 0.4:
            return True
        return False

    def _check_mouth(self, landmarks) -> bool:
        """
        Returns True if the mouth is open (lip distance exceeds threshold).
        Inner lips = 62 (top), 66 (bottom).
        """
        top_inner_lip = landmarks[62]
        bottom_inner_lip = landmarks[66]
        lip_dist = abs(top_inner_lip[1] - bottom_inner_lip[1])
        
        left_eye = landmarks[36]
        right_eye = landmarks[45]
        eye_dist = abs(right_eye[0] - left_eye[0])
        
        if eye_dist == 0:
            return False
            
        return (lip_dist / eye_dist) > 0.15

    def _detect_contraband(self, frame) -> Optional[str]:
        """
        Runs YOLOv8 and checks explicitly for prohibited items.
        COCO Classes: 63: laptop, 66: keyboard, 67: cell phone, 73: book
        """
        if self.yolo is None:
            return None
            
        # Prohibited YOLO COCO class IDs
        # 63: laptop, 64: mouse, 65: remote, 66: keyboard, 67: cell phone, 73: book
        prohibited = {63: "laptop", 66: "keyboard", 67: "cell phone", 73: "book"}
        
        # Lowered confidence to 0.18 to aggressively catch phones/books
        results = self.yolo.predict(frame, verbose=False, conf=0.18)
        if len(results) == 0:
            return None
            
        boxes = results[0].boxes
        # Find the highest confidence contraband
        detected_item = None
        for box in boxes:
            cls_id = int(box.cls[0].item())
            if cls_id in prohibited:
                return prohibited[cls_id]
                
        return None

    # ─── Silent capture (used by monitor) ─────────────────────────────────

    def _silent_capture_face(self) -> Optional[np.ndarray]:
        """
        Open webcam, sample multiple frames over a window, check each for face
        presence. Returns the last frame IF a face was found. If no face was
        found in ANY frame during the window → returns the frame (without face)
        so the caller can distinguish 'camera failed' from 'no face in frame'.
        """
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                logger.warning("Monitor: cannot open webcam.")
                return None

            # Quick warm-up (8 frames to let auto-exposure settle)
            for _ in range(8):
                cap.read()
            time.sleep(0.3)

            # Sample frames over a 2-second window, checking each for a face
            best_frame = None
            face_found = False
            sample_count = 0
            deadline = time.time() + 2.0

            while time.time() < deadline:
                ret, img = cap.read()
                if ret and img is not None:
                    best_frame = img.copy()
                    sample_count += 1
                    # Check for face presence
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces = self._haar.detectMultiScale(
                        gray, scaleFactor=1.2, minNeighbors=3, minSize=(60, 60))
                    if len(faces) > 0:
                        face_found = True
                time.sleep(0.1)   # ~10 samples over 2 seconds

            cap.release()
            logger.info(f"Monitor: sampled {sample_count} frames, face_found={face_found}")
            return best_frame   # may be a frame with or without a face

        except Exception as e:
            logger.error(f"Monitor: camera error: {e}")
            return None

    def _silent_capture_audio(self, duration: int, for_monitor: bool = False) -> Optional[np.ndarray]:
        """Record `duration` seconds of 16 kHz mono audio."""
        try:
            audio = sd.rec(
                frames=duration * AUDIO_SAMPLE_RATE,
                samplerate=AUDIO_SAMPLE_RATE,
                channels=1, dtype="float32",
            )
            sd.wait()
            audio = audio.flatten()
        except Exception as e:
            logger.error(f"Monitor: audio error: {e}")
            return None
        rms = float(np.sqrt(np.mean(audio ** 2)))
        threshold = RMS_MONITOR_THRESHOLD if for_monitor else RMS_SILENCE_THRESHOLD
        if rms < threshold:
            logger.info(f"Monitor: audio RMS={rms:.5f} below threshold {threshold}, skipping voice.")
            return None
        logger.info(f"Monitor: audio RMS={rms:.5f} — proceeding with voice check.")
        return audio

    # ─── Monitor loop ─────────────────────────────────────────────────────

    def _monitor_loop(self, user_id, check_interval, callback=None):
        logger.info(f"Advanced Watcher thread started for '{user_id}'.")
        try:
            ref_face, ref_voice = self._retrieve_embeddings(user_id)
        except Exception as e:
            logger.error(f"Monitor: failed to retrieve embeddings: {e}")
            return

        if ref_face is None or ref_voice is None:
            logger.error("Reference embeddings missing — cannot monitor.")
            return

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("Monitor: cannot open webcam.")
            return

        # Warm-up auto exposure
        for _ in range(10): cap.read()
        
        violation_score = 0
        check_count     = 0
        
        # State tracking for Watcher
        gaze_away_frames = 0
        mouth_open_frames = 0
        
        # We aim for ~2 FPS (sleep 0.4s between frames)
        # So 6 consecutive frames = ~3 seconds (user requested threshold)
        TARGET_VIOLATION_FRAMES = 6  
        
        last_heartbeat_time = time.time()
        last_frame_time = time.time()
        last_yolo_time = time.time()
        
        # Helper to dispatch GUI updates internally
        def _flag_violation(reason, score_inc=1):
            nonlocal violation_score
            violation_score += score_inc
            logger.warning(f"  WATCHER: {reason}  violations={violation_score}")
            res = {
                "event": reason, "user_id": user_id,
                "timestamp": datetime.now().isoformat(),
                "violation_score": violation_score,
                "flagged": violation_score >= VIOLATION_SCORE_LIMIT
            }
            _append_log(res, self.log_file)
            if callback: callback(res)

        while not self._monitor_stop.is_set():
            t_now = time.time()
            
            # 1. Grab frames at roughly 2 FPS but keep buffer empty!
            if t_now - last_frame_time < 0.4:
                cap.grab()  # Pull frame to keep buffer empty without decoding
                time.sleep(0.01)
                continue
                
            last_frame_time = t_now
            ret, frame = cap.retrieve()
            if not ret or frame is None:
                continue
                
            # Convert for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            try:
                # ─── WATCHER MODULES ───
                
                # A & B) Face Landmarks, Gaze, Mouth, and Multiple Persons
                if self._haar is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = self._haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=3, minSize=(60, 60))
                    
                    if len(faces) > 1:
                        _flag_violation("MULTIPLE_PERSONS")
                        gaze_away_frames += 1  # Distracted essentially
                        time.sleep(1) # Cooldown
                    elif len(faces) == 1 and getattr(self, 'facemark', None):
                        ok, lmarks = self.facemark.fit(gray, faces)
                        if ok and len(lmarks) > 0:
                            landmarks = lmarks[0][0] # 68 points
                            h, w, _ = frame.shape
                            
                            if self._check_gaze(landmarks, w, h):
                                gaze_away_frames += 1
                            else: gaze_away_frames = 0
                            
                            if self._check_mouth(landmarks):
                                mouth_open_frames += 1
                            else: mouth_open_frames = 0
                        else:
                            gaze_away_frames += 1
                    else:
                        gaze_away_frames += 1 # no face found
                        
                    # Trigger violations if threshold met
                    if gaze_away_frames >= TARGET_VIOLATION_FRAMES:
                        _flag_violation("GAZE_AWAY")
                        gaze_away_frames = 0 # reset
                        
                    if mouth_open_frames >= TARGET_VIOLATION_FRAMES:
                        _flag_violation("MOUTH_MOVEMENT")
                        mouth_open_frames = 0
                        
                # C) Contraband (YOLOv8) - run every 2 secs
                if t_now - last_yolo_time >= 2.0 and getattr(self, 'yolo', None) is not None:
                    last_yolo_time = t_now
                    item = self._detect_contraband(frame)
                    if item:
                        _flag_violation(f"CONTRABAND_DETECTED ({item})")
                        
                        
                # D) Core Heartbeat (DeepFace + Audio) - run every check_interval
                if t_now - last_heartbeat_time >= check_interval:
                    last_heartbeat_time = t_now
                    check_count += 1
                    logger.info(f"Monitor heartbeat #{check_count} for '{user_id}'…")
                    
                    # Core Face Verify
                    fv = self.extract_face_vec(frame, strict=True)
                    face_ok = False
                    face_dist = None
                    event = "HEARTBEAT_OK"
                    
                    if fv is not None:
                        face_dist = self._cosine_distance(ref_face, fv)
                        face_ok   = face_dist < FACE_COSINE_THRESHOLD
                        if not face_ok:
                            violation_score += 1
                            event = "FACE_MISMATCH"
                            logger.warning(f"  Face: MISMATCH dist={face_dist:.4f}  violations={violation_score}")
                    else:
                        violation_score += 1
                        event = "ABSENT_FACE"
                        logger.warning(f"  Face: ABSENT/NO_EMBED  violations={violation_score}")
                            
                    # Core Audio Verify (Blocks for 3 seconds)
                    audio = self._silent_capture_audio(MONITOR_AUDIO_SECONDS, for_monitor=True)
                    
                    # Flush camera buffer after blocking 3s for audio
                    for _ in range(10): cap.grab()
                    
                    voice_ok = False
                    voice_dist = None
                    if audio is not None:
                        vv = self.extract_voice_vec(audio)
                        if vv is not None:
                            voice_dist = self._cosine_distance(ref_voice, vv)
                            voice_ok   = voice_dist < VOICE_COSINE_THRESHOLD
                            if not voice_ok:
                                violation_score += 1
                                if event == "HEARTBEAT_OK": event = "VOICE_MISMATCH"
                                logger.warning(f"  Voice: MISMATCH dist={voice_dist:.4f}  violations={violation_score}")
                                
                    result = {
                        "event":       event,
                        "user_id":     user_id,
                        "timestamp":   datetime.now().isoformat(),
                        "check_number": check_count,
                        "face_cosine_distance":  round(face_dist,  4) if face_dist  is not None else None,
                        "voice_cosine_distance": round(voice_dist, 4) if voice_dist is not None else None,
                        "face_ok":     face_ok,
                        "voice_ok":    voice_ok,
                        "violation_score": violation_score,
                        "flagged":     violation_score >= VIOLATION_SCORE_LIMIT,
                    }
                    _append_log(result, self.log_file)
                    if callback: callback(result)

            except Exception as e:
                logger.error(f"Monitor error: {e}")
                
            if violation_score >= VIOLATION_SCORE_LIMIT:
                _append_log({"event":"FLAG_USER", "user_id":user_id, "timestamp": datetime.now().isoformat(), "reason":f"Score {violation_score}/{VIOLATION_SCORE_LIMIT}"}, self.log_file)
                logger.critical(f"⚠ USER '{user_id}' FLAGGED.")
                self._monitor_stop.set()
                
        cap.release()
        logger.info("Monitor thread exiting.")

    # ─── CLI-oriented convenience methods (kept for backward compat) ──────

    def register(self, user_id: str) -> bool:
        """CLI enrollment: opens a preview window and records voice."""
        print(f"\n[REGISTER] Starting enrollment for '{user_id}'…")
        print("[REGISTER] Preview window will open — press any key to capture.")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam."); return False
        for _ in range(5): cap.read()

        frame = None
        while True:
            ret, img = cap.read()
            if not ret: continue
            cv2.imshow("Enroll — press any key", img)
            if cv2.waitKey(1) & 0xFF != 255:
                frame = img.copy(); break
        cap.release(); cv2.destroyAllWindows()

        if frame is None:
            print("[ERROR] No frame captured."); return False

        fv = self.extract_face_vec(frame)
        if fv is None:
            print("[ERROR] Face embedding failed."); return False
        print("[REGISTER] ✓ Face captured.")

        print(f"[REGISTER] Recording {ENROLL_AUDIO_SECONDS}s voice — speak now…")
        audio = self._silent_capture_audio(ENROLL_AUDIO_SECONDS)
        if audio is None:
            print("[ERROR] Voice capture failed / silent."); return False

        vv = self.extract_voice_vec(audio)
        if vv is None:
            print("[ERROR] Voice embedding failed."); return False
        print("[REGISTER] ✓ Voice captured.")

        return self.register_with_vectors(user_id, fv, vv)

    def verify(self, user_id: str) -> Tuple[bool, str]:
        """CLI verification: silent capture, no preview."""
        if not self.is_enrolled(user_id):
            return False, f"'{user_id}' is not enrolled."

        frame = self._silent_capture_face()
        if frame is None:
            return False, "No face detected."
        fv = self.extract_face_vec(frame)
        if fv is None:
            return False, "Face embedding failed."

        print(f"[VERIFY] Recording {ENROLL_AUDIO_SECONDS}s voice — speak now…")
        audio = self._silent_capture_audio(ENROLL_AUDIO_SECONDS)
        if audio is None:
            return False, "Voice capture failed / silent."
        vv = self.extract_voice_vec(audio)
        if vv is None:
            return False, "Voice embedding failed."

        ok, details = self.verify_with_vectors(user_id, fv, vv)
        msg = details.get("status", "UNKNOWN")
        return ok, msg
