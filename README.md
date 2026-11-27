# BIAS(a college) Smart Attendance System

Single-file Flask + OpenCV face-recognition attendance app, with automatic
Excel logging (embedded student photo, In-Time, Out-Time, late status).

## Folder contents

```
BIAS_Attendance_System/
├── app.py                 <- the whole app (backend + HTML/CSS/JS in one file)
├── requirements.txt
├── README.md              <- you are here
├── registered_faces/      <- put the student's reference photo here
├── student_photos/        <- auto-filled: daily attendance snapshot photos
└── cascades/               <- auto-filled: face-detection data file (see below)
```

`student_photos/` and `cascades/` start empty — the app fills them in
automatically the first time it runs. `attendance_records.xlsx` and
`attendance_log.csv` (the attendance output files) are also created
automatically in this same folder on first run.

## Setup (Windows PowerShell)

1. Open PowerShell **in this folder** (`BIAS_Attendance_System`):
   ```powershell
   cd C:\path\to\BIAS_Attendance_System
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

   > This pins `opencv-contrib-python==4.10.0.84` on purpose — see
   > "Why the OpenCV error kept happening" below.

3. Add the student's photo into `registered_faces/`, named **exactly**
   `nikhil.png` (a clear, front-facing photo works best). To use a
   different filename or a different student, edit the configuration
   block at the top of `app.py`:
   ```python
   STUDENT_ID     = "BIAS-2026-27"
   STUDENT_NAME   = "Nikhil Tiwari"
   COLLEGE_NAME   = "Birla Institute of Applied Sciences (BIAS)"
   DEPARTMENT     = "Computer Science & Engineering"
   PHOTO_FILENAME = "nikhil.png"
   ```

4. Run it:
   ```powershell
   python app.py
   ```

5. Open **http://127.0.0.1:5000** in your browser and allow camera access.

## Why the OpenCV error kept happening

The error you kept hitting —

```
AttributeError: module 'cv2' has no attribute 'CascadeClassifier'
```
or
```
cv2.error: ... !empty() in function 'cv::CascadeClassifier::detectMultiScale'
Can't open file: '...\site-packages\cv2\data\haarcascade_frontalface_default.xml'
```

— is **not** a bug in `app.py`. It happens because the newest
`opencv-contrib-python` release on PyPI (version `5.0.0.x`) ships with its
bundled face-detection data folder (`cv2/data/`) **empty** on some
platforms. No matter how many times you reinstall that exact version, the
data file still won't be there.

**The fix in this package:** `requirements.txt` installs a specific older,
known-good version (`4.10.0.84`) that does ship the data file correctly.
As a second layer of safety, `app.py` also auto-downloads the missing
cascade file into the local `cascades/` folder if it's ever not found —
so even if you end up on a different OpenCV version later, the app will
self-heal (as long as the machine has internet access at that moment).

If you ever want to reinstall from scratch:
```powershell
pip uninstall opencv-python opencv-python-headless opencv-contrib-python -y
pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__); print(cv2.CascadeClassifier)"
```
The last command should print a version number and
`<class 'cv2.CascadeClassifier'>` with no error.

## How attendance recording works

- First time the registered student is recognized each day → **In-Time**
  is recorded (Excel row created with their photo).
- Out-Time stays **blank** until they're seen again.
- Student must be **out of camera view for 60+ seconds** before a second
  sighting counts as a new scan (so standing still doesn't double-trigger).
  Adjust `SCAN_GAP_SECONDS` in `app.py` if needed.
- Second genuine scan that day → **Out-Time** is recorded on the same row,
  then locked — later scans that day don't change it.
- **Late Status** is computed automatically from the arrival time:
  - On time (before `ATTENDANCE_LATE_AFTER`, default `09:15`) → `On Time`
  - Late (between `ATTENDANCE_LATE_AFTER` and `ATTENDANCE_CLOSE_AFTER`,
    default `09:30`) → e.g. `10 Minutes Late`
  - After `ATTENDANCE_CLOSE_AFTER` → `Attendance Closed (N Minutes Late)`
    — logged, but not counted as a normal present.

All of this is auto-saved to `attendance_records.xlsx` every few seconds
— no manual saving needed. A plain-text backup is also kept in
`attendance_log.csv`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Camera not available / black video feed | Check no other app (Zoom, Teams, another Python process) is using the webcam; try changing `CAMERA_INDEX` in `app.py` to `1` if you have multiple cameras. |
| "No face could be detected inside the registered photo" | Use a clearer, front-facing, well-lit photo; make sure the face isn't tiny or turned sideways. |
| Recognizes the right person as "UNKNOWN" | Lower `RECOGNITION_THRESHOLD` won't help — raise it slightly (e.g. 80) in `app.py`; also try a better-lit registration photo. |
| Excel file not updating | Check the yellow/red banner at the top of the page — it will say if `openpyxl`/`Pillow` are missing (`pip install -r requirements.txt` covers this). |
