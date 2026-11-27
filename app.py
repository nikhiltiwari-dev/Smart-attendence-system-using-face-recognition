

import os
import csv
import time
import threading
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, render_template_string, jsonify, send_from_directory, abort

try:
    import openpyxl
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False


def _verify_opencv_install():
    
    missing = [
        attr for attr in ("CascadeClassifier", "VideoCapture", "imencode", "data")
        if not hasattr(cv2, attr)
    ]
    if missing:
        raise SystemExit(
            "\n"
            "============================================================\n"
            "  OpenCV did not load correctly (missing: " + ", ".join(missing) + ").\n"
            "  This is almost always caused by conflicting opencv packages,\n"
            "  a broken install, or a local file/folder named 'cv2' shadowing\n"
            "  the real library. Fix it with:\n\n"
            "      pip uninstall opencv-python opencv-python-headless opencv-contrib-python -y\n"
            "      pip install opencv-contrib-python\n\n"
            "  Then verify with:\n"
            "      python -c \"import cv2; print(cv2.__version__)\"\n"
            "============================================================\n"
        )
    if not hasattr(cv2, "face"):
        print(
            "[WARNING] cv2.face is missing — you likely have plain 'opencv-python' "
            "installed instead of 'opencv-contrib-python'. Face recognition will be "
            "disabled (every scan will show ACCESS DENIED) until you run:\n"
            "    pip uninstall opencv-python -y\n"
            "    pip install opencv-contrib-python\n"
        )


_verify_opencv_install()

# ============================================================
# ================  EDITABLE CONFIGURATION  =================
# ============================================================
STUDENT_ID     = "BIAS-2026-27"
STUDENT_NAME   = "Nikhil Tiwari"
COLLEGE_NAME   = "Birla Institute of Applied Sciences (BIAS)"
DEPARTMENT     = "Computer Science & Engineering"
PHOTO_FILENAME = "nikhil.png"

REGISTERED_FACES_DIR  = "registered_faces"
REGISTERED_PHOTO_PATH = os.path.join(REGISTERED_FACES_DIR, PHOTO_FILENAME)
ATTENDANCE_CSV         = "attendance_log.csv"          # simple backup log (always written)
EXCEL_ATTENDANCE_FILE  = "attendance_records.xlsx"      # main attendance sheet (Photo/In/Out/Status)
STUDENT_PHOTOS_DIR     = "student_photos"               # per-day snapshot photos, embedded in Excel


ATTENDANCE_LATE_AFTER  = "09:15"
ATTENDANCE_CLOSE_AFTER = "09:30"

CAMERA_INDEX           = 0     
RECOGNITION_THRESHOLD  = 70   
SCAN_GAP_SECONDS       = 60

FRAME_WIDTH            = 640
FRAME_HEIGHT           = 480
JPEG_QUALITY            = 85
EXCEL_AUTOSAVE_SECONDS  = 5     # how often the workbook is flushed to disk when something changed
DATE_FORMAT             = "%d-%m-%Y"   # e.g. 23-09-2026
TIME_FORMAT             = "%I:%M %p"   # e.g. 09:05 AM
# ============================================================


def _parse_hhmm(value, label):
    try:
        return datetime.strptime(value.strip(), "%H:%M").time()
    except Exception:
        raise SystemExit(
            f'[CONFIG ERROR] {label} must be in 24-hour "HH:MM" format (e.g. "09:15"), '
            f"got: {value!r}"
        )


LATE_AFTER_TIME  = _parse_hhmm(ATTENDANCE_LATE_AFTER, "ATTENDANCE_LATE_AFTER")
CLOSE_AFTER_TIME = _parse_hhmm(ATTENDANCE_CLOSE_AFTER, "ATTENDANCE_CLOSE_AFTER")
if CLOSE_AFTER_TIME < LATE_AFTER_TIME:
    raise SystemExit("[CONFIG ERROR] ATTENDANCE_CLOSE_AFTER must not be earlier than ATTENDANCE_LATE_AFTER.")


# ------------------------------------------------------------
# Face detection / recognition engine
# ------------------------------------------------------------
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
LOCAL_CASCADE_DIR = "cascades"
LOCAL_CASCADE_PATH = os.path.join(LOCAL_CASCADE_DIR, CASCADE_FILENAME)
CASCADE_DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
    + CASCADE_FILENAME
)


def _locate_or_fetch_cascade():
    """Some OpenCV wheel installs (especially on brand-new/unusual Python
    versions) ship without their bundled data/*.xml files, which makes
    cv2.CascadeClassifier silently fail to load ("!empty()" assertion error
    at detect time, with no error at construction time). Try every known
    location first; if none exist, download a fresh copy once and cache it
    locally next to app.py so the app is self-healing."""
    candidates = []

    try:
        candidates.append(os.path.join(cv2.data.haarcascades, CASCADE_FILENAME))
    except Exception:
        pass

    try:
        cv2_dir = os.path.dirname(cv2.__file__)
        candidates.append(os.path.join(cv2_dir, "data", CASCADE_FILENAME))
    except Exception:
        pass

    candidates.append(LOCAL_CASCADE_PATH)

    for path in candidates:
        if path and os.path.isfile(path) and os.path.getsize(path) > 1000:
            return path, None

    # Nothing found on disk — try to download a fresh copy.
    try:
        import urllib.request
        os.makedirs(LOCAL_CASCADE_DIR, exist_ok=True)
        urllib.request.urlretrieve(CASCADE_DOWNLOAD_URL, LOCAL_CASCADE_PATH)
        if os.path.isfile(LOCAL_CASCADE_PATH) and os.path.getsize(LOCAL_CASCADE_PATH) > 1000:
            return LOCAL_CASCADE_PATH, None
    except Exception as e:
        pass

    return None, (
        "The Haar cascade face-detection data file is missing from your OpenCV "
        "install and could not be auto-downloaded (no internet access?). "
        "Fix by reinstalling OpenCV:\n"
        "    pip uninstall opencv-contrib-python -y\n"
        "    pip install opencv-contrib-python\n"
        "or manually download '" + CASCADE_FILENAME + "' from the OpenCV GitHub "
        "repo and place it in a '" + LOCAL_CASCADE_DIR + "/' folder next to app.py."
    )


class FaceEngine:
    """Wraps Haar-cascade face detection + a single-identity LBPH recognizer."""

    def __init__(self):
        self.face_cascade = None
        self.recognizer = None
        self.has_registered_face = False
        self.load_error = None

        cascade_path, cascade_error = _locate_or_fetch_cascade()
        if cascade_error:
            self.load_error = cascade_error
            return

        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            self.load_error = (
                f"Found a cascade file at '{cascade_path}' but OpenCV could not "
                f"load it (file may be corrupted). Delete it and restart the app "
                f"so it can be re-downloaded."
            )
            return

        self._train()

    def _augment(self, face_img):
        """Generate a handful of variants of the single registered face so
        the LBPH recognizer has slightly more to work with."""
        variants = [face_img, cv2.flip(face_img, 1)]
        variants.append(cv2.convertScaleAbs(face_img, alpha=1.15, beta=0))   # brighter
        variants.append(cv2.convertScaleAbs(face_img, alpha=0.85, beta=0))   # darker
        variants.append(cv2.convertScaleAbs(face_img, alpha=1.0, beta=25))   # +brightness
        variants.append(cv2.convertScaleAbs(face_img, alpha=1.0, beta=-25))  # -brightness
        return variants

    def _train(self):
        if not os.path.isfile(REGISTERED_PHOTO_PATH):
            self.load_error = (
                f'No registered photo found at "{REGISTERED_PHOTO_PATH}". '
                f'Add a photo named "{PHOTO_FILENAME}" inside the '
                f'"{REGISTERED_FACES_DIR}/" folder and restart the app.'
            )
            return

        img = cv2.imread(REGISTERED_PHOTO_PATH)
        if img is None:
            self.load_error = "Registered photo exists but could not be read (unsupported/corrupt file)."
            return

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )
        if len(faces) == 0:
            self.load_error = "No face could be detected inside the registered photo. Use a clearer, front-facing photo."
            return

        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_crop = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
        samples = self._augment(face_crop)
        labels = np.array([1] * len(samples))

        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        except AttributeError:
            self.load_error = (
                "opencv-contrib-python is required for face recognition. "
                "Install it with: pip install opencv-contrib-python"
            )
            return

        try:
            self.recognizer.train(samples, labels)
            self.has_registered_face = True
        except Exception as e:
            self.load_error = f"Failed to train face recognizer: {e}"

    def detect_and_identify(self, frame_bgr):
        """Returns a list of {box, match, confidence} for every face found."""
        if self.face_cascade is None or self.face_cascade.empty():
            return []
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(110, 110)
        )
        results = []
        for (x, y, w, h) in faces:
            match = False
            confidence = None
            if self.has_registered_face:
                face_crop = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
                try:
                    label, dist = self.recognizer.predict(face_crop)
                    confidence = round(float(dist), 1)
                    if label == 1 and dist <= RECOGNITION_THRESHOLD:
                        match = True
                except Exception:
                    pass
            results.append({"box": (x, y, w, h), "match": match, "confidence": confidence})
        return results


# ------------------------------------------------------------
# Attendance manager — Excel sheet (+ CSV backup) with embedded photos.
# In-Time and Out-Time are two SEPARATE scan events:
#   Scan 1 (per day) -> In-Time recorded, Out-Time left blank.
#   Scan 2 (per day) -> Out-Time recorded (locked in — never overwritten again).
#   Scan 3+          -> ignored; nothing changes.
# "Scan" here means the student reappears after being out of camera view
# for at least SCAN_GAP_SECONDS — continuous presence in front of the
# camera is treated as a single ongoing scan, not a new one each frame.
# ------------------------------------------------------------
EXCEL_HEADERS = ["Student Name", "Date", "Photo", "In-Time", "Out-Time", "Late Status"]


class AttendanceManager:
    """Owns today's (and past) attendance sessions in memory, mirrors every
    change into an Excel workbook with an embedded student photo per row,
    and applies the late / attendance-closing policy automatically."""

    def __init__(self, excel_path, photos_dir, csv_path):
        self.excel_path = excel_path
        self.photos_dir = photos_dir
        self.csv_path = csv_path
        self.lock = threading.Lock()
        self.sessions = {}      # (date_str, student_id) -> session dict
        self.row_index = {}     # (date_str, student_id) -> excel row number
        self._dirty = False
        self.excel_enabled = OPENPYXL_AVAILABLE
        self.excel_error = None

        os.makedirs(self.photos_dir, exist_ok=True)

        self.wb = None
        self.ws = None
        if self.excel_enabled:
            try:
                self.wb, self.ws = self._load_or_create_workbook()
            except Exception as e:
                self.excel_enabled = False
                self.excel_error = f"Could not initialize Excel workbook ({e}). Falling back to CSV only."
        else:
            self.excel_error = (
                "openpyxl/Pillow not installed — attendance is being logged to CSV only. "
                "Run: pip install openpyxl Pillow  (then restart) to enable the Excel sheet."
            )

    # ---------------- workbook setup ----------------
    def _load_or_create_workbook(self):
        if os.path.isfile(self.excel_path):
            try:
                wb = openpyxl.load_workbook(self.excel_path)
                ws = wb.active
                self._reindex_existing_rows(ws)
                return wb, ws
            except Exception as e:
                print(f"[WARN] Could not open existing '{self.excel_path}' ({e}); creating a new one.")

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Attendance"
        self._write_header(ws)
        return wb, ws

    def _write_header(self, ws):
        header_font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
        header_fill = PatternFill("solid", fgColor="1F2937")
        for col, title in enumerate(EXCEL_HEADERS, start=1):
            cell = ws.cell(row=1, column=col, value=title)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
        widths = [20, 13, 14, 13, 13, 24]
        for i, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = "A2"

    def _reindex_existing_rows(self, ws):
        """Rebuild in-memory sessions from an existing workbook so that
        restarting the app mid-day doesn't create duplicate rows, and so a
        pending (blank) Out-Time is still recognized as pending after a
        restart. The sheet has no ID column (single-student system), so a
        row is matched to the configured student purely by date."""
        for row in range(2, ws.max_row + 1):
            name = ws.cell(row=row, column=1).value
            date_val = ws.cell(row=row, column=2).value
            in_val = ws.cell(row=row, column=4).value
            out_val = ws.cell(row=row, column=5).value
            late_status_val = ws.cell(row=row, column=6).value
            if not name or not date_val:
                continue

            date_str = str(date_val)
            key = (date_str, STUDENT_ID)
            self.row_index[key] = row

            try:
                in_dt = datetime.strptime(f"{date_str} {in_val}", f"{DATE_FORMAT} {TIME_FORMAT}")
            except Exception:
                continue

            out_dt = None
            if out_val:
                try:
                    out_dt = datetime.strptime(f"{date_str} {out_val}", f"{DATE_FORMAT} {TIME_FORMAT}")
                except Exception:
                    out_dt = None

            self.sessions[key] = {
                "student_id": STUDENT_ID,
                "name": name,
                "date": date_str,
                "in_time": in_dt,
                "out_time": out_dt,
                "late_status": late_status_val or "On Time",
                "photo_path": self._guess_photo_path(STUDENT_ID, date_str),
            }

    def _guess_photo_path(self, student_id, date_str):
        path = os.path.join(self.photos_dir, f"{student_id}_{date_str}.jpg")
        return path if os.path.isfile(path) else None

    # ---------------- policy helpers ----------------
    def _late_status(self, now):
        """Single combined label for the 'Late Status' column."""
        current_time = now.time()
        threshold_dt = datetime.combine(now.date(), LATE_AFTER_TIME)
        minutes_late = max(0, round((now - threshold_dt).total_seconds() / 60))

        if current_time > CLOSE_AFTER_TIME:
            return f"Attendance Closed ({minutes_late} Minutes Late)" if minutes_late > 0 else "Attendance Closed"
        elif current_time > LATE_AFTER_TIME:
            return f"{minutes_late} Minutes Late"
        else:
            return "On Time"

    def _save_photo(self, student_id, date_str, face_bgr_crop):
        if face_bgr_crop is None or face_bgr_crop.size == 0:
            return None
        filename = f"{student_id}_{date_str}.jpg"
        path = os.path.join(self.photos_dir, filename)
        try:
            thumb = cv2.resize(face_bgr_crop, (160, 160))
            cv2.imwrite(path, thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            return path
        except Exception as e:
            print(f"[WARN] Could not save student photo: {e}")
            return None

    # ---------------- core API ----------------
    def record_sighting(self, student_id, name, face_bgr_crop):
        """Call this on every genuine "scan event" (see module note above —
        the caller is responsible for only calling this on reappearance
        after a gap, not on every frame of continuous presence).

        1st call today  -> creates the row, sets In-Time, leaves Out-Time blank.
        2nd call today   -> sets Out-Time on that same row, then locks it.
        3rd+ calls today -> no-op; nothing is overwritten.
        """
        now = datetime.now()
        today_str = now.strftime(DATE_FORMAT)
        key = (today_str, student_id)

        with self.lock:
            session = self.sessions.get(key)

            if session is None:
                # ---- Scan #1 of the day: In-Time only ----
                late_status = self._late_status(now)
                photo_path = self._save_photo(student_id, today_str, face_bgr_crop)

                session = {
                    "student_id": student_id,
                    "name": name,
                    "date": today_str,
                    "in_time": now,
                    "out_time": None,
                    "late_status": late_status,
                    "photo_path": photo_path,
                }
                self.sessions[key] = session
                self._append_row(session)
                self._append_csv_event(session, "IN")
                self._dirty = True

            elif session["out_time"] is None:
                # ---- Scan #2 of the day: Out-Time, then it's locked ----
                session["out_time"] = now
                self._update_out_time_cell(key, now)
                self._append_csv_event(session, "OUT")
                self._dirty = True

            # else: Out-Time already recorded -> ignore every further scan.

            return dict(session)

    def get_today_session(self, student_id):
        today_str = datetime.now().strftime(DATE_FORMAT)
        with self.lock:
            s = self.sessions.get((today_str, student_id))
            return dict(s) if s else None

    def get_log_entries(self, limit=25):
        with self.lock:
            ordered = sorted(self.sessions.values(), key=lambda s: s["in_time"], reverse=True)[:limit]
            entries = []
            for s in ordered:
                entries.append({
                    "id": s["student_id"],
                    "name": s["name"],
                    "date": s["date"],
                    "in_time": s["in_time"].strftime(TIME_FORMAT),
                    "out_time": s["out_time"].strftime(TIME_FORMAT) if s["out_time"] else None,
                    "late_status": s["late_status"],
                    "photo_url": (
                        f"/photos/{os.path.basename(s['photo_path'])}"
                        if s.get("photo_path") else None
                    ),
                })
            return entries

    # ---------------- Excel row writers ----------------
    def _append_row(self, session):
        if not self.excel_enabled:
            return
        try:
            row = self.ws.max_row + 1
            self.ws.cell(row=row, column=1, value=session["name"])
            self.ws.cell(row=row, column=2, value=session["date"])
            self.ws.cell(row=row, column=4, value=session["in_time"].strftime(TIME_FORMAT))
            # column 5 (Out-Time) intentionally left blank until scan #2
            self.ws.cell(row=row, column=6, value=session["late_status"])
            self.ws.row_dimensions[row].height = 60

            if session["photo_path"] and os.path.isfile(session["photo_path"]):
                try:
                    img = XLImage(session["photo_path"])
                    img.width, img.height = 70, 70
                    self.ws.add_image(img, f"C{row}")
                except Exception as e:
                    print(f"[WARN] Could not embed photo into Excel row {row}: {e}")

            self.row_index[(session["date"], session["student_id"])] = row
        except Exception as e:
            print(f"[WARN] Could not append attendance row to Excel: {e}")

    def _update_out_time_cell(self, key, now):
        if not self.excel_enabled:
            return
        row = self.row_index.get(key)
        if not row:
            return
        try:
            self.ws.cell(row=row, column=5, value=now.strftime(TIME_FORMAT))
        except Exception as e:
            print(f"[WARN] Could not update out-time in Excel: {e}")

    def _append_csv_event(self, session, event):
        """Append-only raw backup log — one line per scan EVENT (not one
        line per student per day), since a plain CSV can't easily be
        edited in place the way the Excel row is."""
        file_exists = os.path.isfile(self.csv_path)
        try:
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["id", "name", "date", "event", "time", "late_status"]
                )
                if not file_exists:
                    writer.writeheader()
                event_time = session["in_time"] if event == "IN" else session["out_time"]
                writer.writerow({
                    "id": session["student_id"],
                    "name": session["name"],
                    "date": session["date"],
                    "event": event,
                    "time": event_time.strftime(TIME_FORMAT),
                    "late_status": session["late_status"],
                })
        except Exception as e:
            print(f"[WARN] Could not write attendance CSV: {e}")

    # ---------------- background autosave ----------------
    def autosave_loop(self, interval):
        while True:
            time.sleep(interval)
            self.save_now(only_if_dirty=True)

    def save_now(self, only_if_dirty=False):
        if not self.excel_enabled:
            return
        with self.lock:
            if only_if_dirty and not self._dirty:
                return
            try:
                self.wb.save(self.excel_path)
                self._dirty = False
            except Exception as e:
                print(f"[WARN] Could not save attendance Excel file: {e}")


# ------------------------------------------------------------
# Global app state
# ------------------------------------------------------------
app = Flask(__name__)
face_engine = FaceEngine()
attendance_manager = AttendanceManager(EXCEL_ATTENDANCE_FILE, STUDENT_PHOTOS_DIR, ATTENDANCE_CSV)

state_lock = threading.Lock()
app_state = {
    "status": "idle",       # idle | granted | denied
    "confidence": None,
    "camera_error": None,
    "last_update": None,
}

_last_face_seen_ts = None   # monotonic timestamp of the last frame the registered
                             # student's face was seen in — used to detect a real
                             # "gone, then back" gap (a new scan) vs. one continuous look

camera_lock = threading.Lock()
_camera = None


def get_camera():
    global _camera
    with camera_lock:
        if _camera is None or not _camera.isOpened():
            try:
                cam = cv2.VideoCapture(CAMERA_INDEX)
                cam.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                cam.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                _camera = cam if cam.isOpened() else None
            except Exception:
                _camera = None
        return _camera


def make_placeholder_frame(text, subtext=""):
    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    frame[:] = (8, 5, 5)
    cv2.putText(frame, text, (24, FRAME_HEIGHT // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 60, 255), 2, cv2.LINE_AA)
    if subtext:
        cv2.putText(frame, subtext, (24, FRAME_HEIGHT // 2 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    return frame


# ------------------------------------------------------------
# MJPEG video stream generator
# ------------------------------------------------------------
def gen_frames():
    global _last_face_seen_ts
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

    while True:
        cam = get_camera()

        if cam is None:
            with state_lock:
                app_state["camera_error"] = (
                    f"Cannot access camera index {CAMERA_INDEX}. "
                    f"Check that a webcam is connected and not in use by another app."
                )
                app_state["status"] = "idle"
            placeholder = make_placeholder_frame("CAMERA NOT AVAILABLE",
                                                  "Check connection / permissions")
            ok, buffer = cv2.imencode(".jpg", placeholder, encode_params)
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            time.sleep(1.0)
            continue

        success, frame = cam.read()
        if not success or frame is None:
            with state_lock:
                app_state["camera_error"] = "Failed to read a frame from the camera."
            time.sleep(0.3)
            continue

        with state_lock:
            app_state["camera_error"] = None

        frame = cv2.flip(frame, 1)
        results = face_engine.detect_and_identify(frame)

        status = "idle"
        confidence_out = None

        if results:
            # Focus on the largest detected face
            r = max(results, key=lambda item: item["box"][2] * item["box"][3])
            x, y, w, h = r["box"]
            confidence_out = r["confidence"]

            if r["match"]:
                status = "granted"
                color = (136, 255, 0)     # BGR approx for neon green #00ff88

                # Only treat this as a new "scan event" if the student was OUT
                # of view for at least SCAN_GAP_SECONDS beforehand. Otherwise
                # they're still just standing in front of the camera from the
                # scan that already fired — don't fire another one.
                now_mono = time.monotonic()
                last_seen = _last_face_seen_ts
                _last_face_seen_ts = now_mono
                if last_seen is None or (now_mono - last_seen) >= SCAN_GAP_SECONDS:
                    face_crop = frame[y:y + h, x:x + w].copy()
                    attendance_manager.record_sighting(STUDENT_ID, STUDENT_NAME, face_crop)
            else:
                status = "denied"
                color = (85, 0, 255)      # BGR approx for neon red #ff0055

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label_text = "MATCH" if r["match"] else "UNKNOWN"
            cv2.putText(frame, label_text, (x, max(0, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        with state_lock:
            app_state["status"] = status
            app_state["confidence"] = confidence_out
            app_state["last_update"] = time.time()

        ok, buffer = cv2.imencode(".jpg", frame, encode_params)
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


# ------------------------------------------------------------
# Routes
# ------------------------------------------------------------
@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        student_id=STUDENT_ID,
        student_name=STUDENT_NAME,
        college_name=COLLEGE_NAME,
        department=DEPARTMENT,
        face_load_error=face_engine.load_error,
    )


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    with state_lock:
        snapshot = dict(app_state)

    snapshot["student"] = None
    if snapshot["status"] == "granted":
        today_session = attendance_manager.get_today_session(STUDENT_ID)
        snapshot["student"] = {
            "id": STUDENT_ID,
            "name": STUDENT_NAME,
            "college": COLLEGE_NAME,
            "department": DEPARTMENT,
            "late_status": today_session["late_status"] if today_session else None,
            "in_time": today_session["in_time"].strftime(TIME_FORMAT) if today_session else None,
            "out_time": (
                today_session["out_time"].strftime(TIME_FORMAT)
                if today_session and today_session["out_time"] else None
            ),
        }

    snapshot["log"] = attendance_manager.get_log_entries(limit=25)
    snapshot["face_registered"] = face_engine.has_registered_face
    snapshot["face_error"] = face_engine.load_error
    snapshot["excel_error"] = attendance_manager.excel_error
    return jsonify(snapshot)


@app.route("/photos/<path:filename>")
def student_photo(filename):
    if "/" in filename or "\\" in filename or ".." in filename:
        abort(404)
    full_path = os.path.join(STUDENT_PHOTOS_DIR, filename)
    if not os.path.isfile(full_path):
        abort(404)
    return send_from_directory(STUDENT_PHOTOS_DIR, filename)


# ------------------------------------------------------------
# HTML / CSS / JS  (single-file front-end)
# ------------------------------------------------------------
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BIAS Smart Attendance System</title>
<style>
  :root{
    --bg: #010105;
    --green: #00ff88;
    --red: #ff0055;
    --cyan: #00e5ff;
    --panel: rgba(15, 18, 30, 0.55);
    --panel-border: rgba(0, 229, 255, 0.25);
  }

  *{ box-sizing: border-box; margin:0; padding:0; }

  html,body{
    height:100%;
    background: var(--bg);
    color:#e8f6ff;
    font-family: 'Segoe UI', 'Consolas', monospace, sans-serif;
    overflow-x:hidden;
  }

  /* ---------- Animated background grid ---------- */
  .grid-floor{
    position:fixed; inset:0;
    z-index:0;
    background-image:
      linear-gradient(rgba(0,229,255,0.18) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,229,255,0.18) 1px, transparent 1px);
    background-size: 42px 42px;
    transform: perspective(500px) rotateX(65deg) translateY(-10%) scale(2.2);
    transform-origin: bottom;
    animation: gridMove 6s linear infinite;
    opacity:0.35;
  }
  @keyframes gridMove{
    0%{ background-position: 0 0, 0 0; }
    100%{ background-position: 0 42px, 42px 0; }
  }

  .energy-stream{
    position:fixed; inset:0; z-index:0; pointer-events:none;
    background:
      radial-gradient(circle at 15% 20%, rgba(0,255,136,0.10), transparent 40%),
      radial-gradient(circle at 85% 15%, rgba(0,229,255,0.12), transparent 40%),
      radial-gradient(circle at 50% 90%, rgba(255,0,85,0.08), transparent 45%);
    animation: pulseBg 8s ease-in-out infinite alternate;
  }
  @keyframes pulseBg{
    0%{ opacity:0.6; }
    100%{ opacity:1; }
  }

  .scanlines{
    position:fixed; inset:0; z-index:1; pointer-events:none;
    background: repeating-linear-gradient(
      to bottom, rgba(255,255,255,0.02) 0px, rgba(255,255,255,0.02) 1px,
      transparent 2px, transparent 4px
    );
    opacity:0.5;
  }

  /* ---------- Layout ---------- */
  .wrap{
    position:relative; z-index:2;
    max-width:1200px; margin:0 auto;
    padding: 28px 20px 60px;
  }

  header{
    text-align:center;
    margin-bottom: 30px;
  }
  header h1{
    font-size: clamp(20px, 3vw, 34px);
    letter-spacing: 3px;
    color:#eafcff;
    text-shadow: 0 0 12px var(--cyan), 0 0 30px rgba(0,229,255,0.5);
    font-weight:700;
  }
  header .sub{
    margin-top:8px;
    color: rgba(232,246,255,0.6);
    letter-spacing:2px;
    font-size: 13px;
    text-transform:uppercase;
  }
  header .sub span{ color: var(--cyan); }

  .alert-banner{
    max-width: 900px; margin: 0 auto 22px; padding: 12px 18px;
    border-radius: 10px;
    background: rgba(255,0,85,0.08);
    border: 1px solid rgba(255,0,85,0.4);
    color: #ffc9dc;
    font-size: 13.5px;
    text-align:center;
    display:none;
  }
  .alert-banner.show{ display:block; }

  main{
    display:grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 26px;
    align-items:start;
  }
  @media (max-width: 900px){
    main{ grid-template-columns: 1fr; }
  }

  /* ---------- Glassmorphism panel ---------- */
  .panel{
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 18px;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 0 30px rgba(0,0,0,0.4), inset 0 0 40px rgba(0,229,255,0.03);
    padding: 20px;
  }

  .panel h2{
    font-size: 13px;
    letter-spacing: 2.5px;
    text-transform:uppercase;
    color: var(--cyan);
    margin-bottom: 16px;
    display:flex; align-items:center; gap:8px;
  }
  .panel h2::before{
    content:""; width:8px; height:8px; border-radius:50%;
    background: var(--cyan); box-shadow: 0 0 8px var(--cyan);
  }

  /* ---------- Camera box ---------- */
  .cam-box{
    position:relative;
    width:100%;
    aspect-ratio: 4 / 3;
    border-radius: 16px;
    overflow:hidden;
    background:#000;
    border: 2px solid rgba(0,229,255,0.35);
    box-shadow: 0 0 25px rgba(0,229,255,0.15);
    transition: box-shadow .35s ease, border-color .35s ease;
  }
  .cam-box.granted{
    border-color: var(--green);
    box-shadow: 0 0 55px 8px rgba(0,255,136,0.55), inset 0 0 60px rgba(0,255,136,0.25);
  }
  .cam-box.denied{
    border-color: var(--red);
    box-shadow: 0 0 55px 8px rgba(255,0,85,0.55), inset 0 0 60px rgba(255,0,85,0.25);
  }

  .cam-box img{
    width:100%; height:100%; object-fit:cover; display:block;
    filter: contrast(1.05) saturate(1.05);
  }

  .laser-line{
    position:absolute; left:0; right:0; height:2px;
    background: linear-gradient(90deg, transparent, var(--cyan), transparent);
    box-shadow: 0 0 14px 3px var(--cyan);
    animation: laserSweep 2.6s cubic-bezier(.45,0,.55,1) infinite;
    z-index:3;
  }
  .cam-box.granted .laser-line{ background: linear-gradient(90deg, transparent, var(--green), transparent); box-shadow: 0 0 14px 3px var(--green); }
  .cam-box.denied .laser-line{ background: linear-gradient(90deg, transparent, var(--red), transparent); box-shadow: 0 0 14px 3px var(--red); }

  @keyframes laserSweep{
    0%{ top:0%; }
    50%{ top:100%; }
    100%{ top:0%; }
  }

  .corner{
    position:absolute; width:34px; height:34px; z-index:3;
    border-color: var(--cyan);
    animation: cornerPulse 1.8s ease-in-out infinite;
  }
  .cam-box.granted .corner{ border-color: var(--green); }
  .cam-box.denied .corner{ border-color: var(--red); }
  .corner.tl{ top:10px; left:10px; border-top:3px solid; border-left:3px solid; }
  .corner.tr{ top:10px; right:10px; border-top:3px solid; border-right:3px solid; }
  .corner.bl{ bottom:10px; left:10px; border-bottom:3px solid; border-left:3px solid; }
  .corner.br{ bottom:10px; right:10px; border-bottom:3px solid; border-right:3px solid; }
  @keyframes cornerPulse{
    0%,100%{ opacity:0.55; }
    50%{ opacity:1; }
  }

  .status-pill{
    position:absolute; top:14px; left:50%; transform:translateX(-50%);
    z-index:4;
    padding: 7px 22px;
    border-radius: 30px;
    font-size:12.5px; font-weight:700; letter-spacing:2px;
    background: rgba(0,0,0,0.55);
    border: 1px solid var(--cyan);
    color: var(--cyan);
    text-shadow: 0 0 8px currentColor;
    transition: all .3s ease;
  }
  .status-pill.granted{ border-color: var(--green); color: var(--green); }
  .status-pill.denied{ border-color: var(--red); color: var(--red); }

  /* ---------- Profile card ---------- */
  .profile-row{
    display:flex; justify-content:space-between;
    padding: 10px 0;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    font-size: 14px;
  }
  .profile-row:last-child{ border-bottom:none; }
  .profile-row .label{ color: rgba(232,246,255,0.55); letter-spacing:1px; text-transform:uppercase; font-size:11px; }
  .profile-row .value{ color:#eafcff; font-weight:600; text-align:right; }

  .profile-empty{
    color: rgba(232,246,255,0.4);
    font-size: 13px;
    text-align:center;
    padding: 30px 10px;
    line-height:1.6;
  }

  .profile-glow{
    text-align:center; margin-bottom: 14px;
  }
  .profile-glow .avatar-ring{
    width:64px; height:64px; margin:0 auto 10px;
    border-radius:50%;
    border:2px solid var(--green);
    box-shadow: 0 0 18px var(--green);
    display:flex; align-items:center; justify-content:center;
    font-size:22px; font-weight:800; color: var(--green);
  }

  /* ---------- Log table ---------- */
  table{ width:100%; border-collapse: collapse; font-size:13px; }
  thead th{
    text-align:left; padding:8px 6px;
    color: rgba(232,246,255,0.55);
    font-size: 10.5px; letter-spacing:1.5px; text-transform:uppercase;
    border-bottom: 1px solid rgba(0,229,255,0.25);
  }
  tbody td{ padding:9px 6px; border-bottom:1px solid rgba(255,255,255,0.06); }
  tbody tr:hover{ background: rgba(0,229,255,0.05); }
  .log-empty{ text-align:center; color: rgba(232,246,255,0.35); padding: 20px 0; font-size:13px; }

  .log-thumb{
    width:36px; height:36px; border-radius:7px; object-fit:cover;
    border:1px solid rgba(0,229,255,0.3);
    display:block;
  }
  .log-thumb-empty{
    width:36px; height:36px; border-radius:7px;
    background: rgba(255,255,255,0.06);
    border:1px solid rgba(255,255,255,0.1);
  }

  .status-pill-sm{
    display:inline-block; padding:3px 10px; border-radius:20px;
    font-size:11px; font-weight:700; letter-spacing:0.5px;
    border:1px solid currentColor;
    white-space:nowrap;
  }
  .status-present{ color: var(--green); background: rgba(0,255,136,0.08); }
  .status-late{ color:#ffb020; background: rgba(255,176,32,0.08); }
  .status-closed{ color: var(--red); background: rgba(255,0,85,0.08); }

  .log-note{
    margin-top:12px; font-size:11px; text-align:center;
    color: rgba(232,246,255,0.35);
  }
  .log-note code{ color: rgba(0,229,255,0.7); }

  .badge-id{
    display:inline-block; padding:2px 8px; border-radius:6px;
    background: rgba(0,229,255,0.12); color: var(--cyan);
    font-size:11px; letter-spacing:1px;
  }

  footer{
    text-align:center; margin-top: 34px;
    color: rgba(232,246,255,0.3); font-size:11.5px; letter-spacing:1px;
  }
</style>
</head>
<body>

<div class="grid-floor"></div>
<div class="energy-stream"></div>
<div class="scanlines"></div>

<div class="wrap">

  <header>
    <h1>BIAS SMART ATTENDANCE SYSTEM</h1>
    <div class="sub">{{ college_name }} &nbsp;&middot;&nbsp; <span>{{ department }}</span></div>
  </header>

  {% if face_load_error %}
  <div class="alert-banner show" id="faceErrorBanner">
    ⚠ {{ face_load_error }}
  </div>
  {% endif %}
  <div class="alert-banner" id="cameraErrorBanner"></div>
  <div class="alert-banner" id="excelErrorBanner"></div>

  <main>
    <!-- CAMERA PANEL -->
    <section class="panel">
      <h2>Live Scanner</h2>
      <div class="cam-box" id="camBox">
        <div class="status-pill" id="statusPill">SCANNING…</div>
        <img src="/video_feed" alt="Live camera feed">
        <div class="laser-line"></div>
        <div class="corner tl"></div>
        <div class="corner tr"></div>
        <div class="corner bl"></div>
        <div class="corner br"></div>
      </div>
    </section>

    <!-- SIDE PANELS -->
    <div style="display:flex; flex-direction:column; gap:26px;">

      <section class="panel">
        <h2>Verified Identity</h2>
        <div id="profileArea">
          <div class="profile-empty">No verified identity yet.<br>Face the camera to begin scanning.</div>
        </div>
      </section>

      <section class="panel">
        <h2>Today's Attendance Log</h2>
        <div style="max-height:320px; overflow-y:auto;">
          <table>
            <thead>
              <tr><th>Photo</th><th>ID</th><th>Name</th><th>In</th><th>Out</th><th>Status</th></tr>
            </thead>
            <tbody id="logBody">
              <tr><td colspan="6" class="log-empty">No entries yet.</td></tr>
            </tbody>
          </table>
        </div>
        <div class="log-note">Full record with embedded photos is saved to <code>attendance_records.xlsx</code></div>
      </section>

    </div>
  </main>

  <footer>BIAS SMART ATTENDANCE SYSTEM &nbsp;|&nbsp; OpenCV + Flask &nbsp;|&nbsp; Automatic Facial Scan Engine</footer>
</div>

<script>
  const camBox        = document.getElementById('camBox');
  const statusPill     = document.getElementById('statusPill');
  const profileArea    = document.getElementById('profileArea');
  const logBody        = document.getElementById('logBody');
  const cameraErrBanner= document.getElementById('cameraErrorBanner');
  const excelErrBanner = document.getElementById('excelErrorBanner');

  let lastAnnounced = null;   // last status we spoke/beeped for
  let audioCtx = null;

  function getAudioCtx(){
    if (!audioCtx){
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    return audioCtx;
  }

  function playTone(freq, duration, type, gainPeak){
    try{
      const ctx = getAudioCtx();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, ctx.currentTime);
      gain.gain.setValueAtTime(0, ctx.currentTime);
      gain.gain.linearRampToValueAtTime(gainPeak, ctx.currentTime + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration);
      osc.connect(gain).connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + duration + 0.05);
    }catch(e){ /* audio may be blocked until user interacts with page */ }
  }

  function playSuccessBeep(){
    playTone(880, 0.14, 'sine', 0.25);
    setTimeout(() => playTone(1320, 0.16, 'sine', 0.22), 140);
  }

  function playDeniedBuzz(){
    playTone(180, 0.35, 'sawtooth', 0.20);
  }

  function speak(text){
    try{
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.0;
      utter.pitch = 1.0;
      window.speechSynthesis.speak(utter);
    }catch(e){ /* speech synthesis unsupported */ }
  }

  function lateStatusBadgeClass(lateStatus){
    if (!lateStatus) return '';
    if (lateStatus === 'On Time') return 'status-present';
    if (lateStatus.startsWith('Attendance Closed')) return 'status-closed';
    if (lateStatus.endsWith('Late')) return 'status-late';
    return '';
  }

  function renderProfile(student){
    if (!student){
      profileArea.innerHTML = '<div class="profile-empty">No verified identity yet.<br>Face the camera to begin scanning.</div>';
      return;
    }
    const initials = student.name.split(' ').map(w => w[0]).join('').slice(0,2).toUpperCase();
    const attendanceRows = student.late_status ? `
      <div class="profile-row"><span class="label">Today's Status</span><span class="value"><span class="status-pill-sm ${lateStatusBadgeClass(student.late_status)}">${student.late_status}</span></span></div>
      <div class="profile-row"><span class="label">In-Time</span><span class="value">${student.in_time || '-'}</span></div>
      <div class="profile-row"><span class="label">Out-Time</span><span class="value">${student.out_time || 'Not yet checked out'}</span></div>
    ` : '';
    profileArea.innerHTML = `
      <div class="profile-glow">
        <div class="avatar-ring">${initials}</div>
      </div>
      <div class="profile-row"><span class="label">Student ID</span><span class="value">${student.id}</span></div>
      <div class="profile-row"><span class="label">Name</span><span class="value">${student.name}</span></div>
      <div class="profile-row"><span class="label">Department</span><span class="value">${student.department}</span></div>
      <div class="profile-row"><span class="label">College</span><span class="value">${student.college}</span></div>
      ${attendanceRows}
    `;
  }

  function renderLog(entries){
    if (!entries || entries.length === 0){
      logBody.innerHTML = '<tr><td colspan="6" class="log-empty">No entries yet.</td></tr>';
      return;
    }
    logBody.innerHTML = entries.map(e => `
      <tr>
        <td>${e.photo_url ? `<img class="log-thumb" src="${e.photo_url}" alt="${e.name}">` : '<div class="log-thumb-empty"></div>'}</td>
        <td><span class="badge-id">${e.id}</span></td>
        <td>${e.name}</td>
        <td>${e.in_time}</td>
        <td>${e.out_time || '<span style="opacity:0.5;">Pending</span>'}</td>
        <td><span class="status-pill-sm ${lateStatusBadgeClass(e.late_status)}">${e.late_status}</span></td>
      </tr>
    `).join('');
  }

  function applyStatus(status){
    camBox.classList.remove('granted', 'denied');
    statusPill.classList.remove('granted', 'denied');

    if (status === 'granted'){
      camBox.classList.add('granted');
      statusPill.classList.add('granted');
      statusPill.textContent = 'ACCESS GRANTED';
    } else if (status === 'denied'){
      camBox.classList.add('denied');
      statusPill.classList.add('denied');
      statusPill.textContent = 'ACCESS DENIED';
    } else {
      statusPill.textContent = 'SCANNING…';
    }
  }

  async function pollStatus(){
    try{
      const res = await fetch('/api/status', { cache: 'no-store' });
      const data = await res.json();

      applyStatus(data.status);
      renderProfile(data.student);
      renderLog(data.log);

      if (data.camera_error){
        cameraErrBanner.textContent = '⚠ ' + data.camera_error;
        cameraErrBanner.classList.add('show');
      } else {
        cameraErrBanner.classList.remove('show');
      }

      if (data.excel_error){
        excelErrBanner.textContent = '⚠ ' + data.excel_error;
        excelErrBanner.classList.add('show');
      } else {
        excelErrBanner.classList.remove('show');
      }

      if (data.status !== lastAnnounced){
        if (data.status === 'granted'){
          playSuccessBeep();
          speak(`Welcome ${data.student ? data.student.name : ''}, Access Granted!`);
        } else if (data.status === 'denied'){
          playDeniedBuzz();
          speak('Access Denied! Unknown face detected.');
        }
        lastAnnounced = data.status;
      }
    }catch(err){
      cameraErrBanner.textContent = '⚠ Lost connection to server.';
      cameraErrBanner.classList.add('show');
    }
  }

  // Unlock audio context on first user interaction (browser autoplay policies)
  document.addEventListener('click', () => { try{ getAudioCtx(); }catch(e){} }, { once:true });

  setInterval(pollStatus, 1000);
  pollStatus();
</script>

</body>
</html>
"""


# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(REGISTERED_FACES_DIR, exist_ok=True)
    os.makedirs(STUDENT_PHOTOS_DIR, exist_ok=True)

    if face_engine.load_error:
        print("=" * 70)
        print("[WARNING]", face_engine.load_error)
        print("The app will still run, but every scan will show ACCESS DENIED")
        print("until a valid registered photo is added and the app restarted.")
        print("=" * 70)

    if attendance_manager.excel_error:
        print("=" * 70)
        print("[WARNING]", attendance_manager.excel_error)
        print("=" * 70)
    else:
        autosave_thread = threading.Thread(
            target=attendance_manager.autosave_loop,
            args=(EXCEL_AUTOSAVE_SECONDS,),
            daemon=True,
        )
        autosave_thread.start()

    print(f"\n  BIAS Smart Attendance System starting...")
    print(f"  Open http://127.0.0.1:5000 in your browser.")
    print(f"  Attendance window: on-time until {ATTENDANCE_LATE_AFTER}, "
          f"late until {ATTENDANCE_CLOSE_AFTER}, closed after that.")
    print(f"  Excel sheet: {EXCEL_ATTENDANCE_FILE}\n")

    try:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        attendance_manager.save_now()
