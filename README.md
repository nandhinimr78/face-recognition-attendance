# AI Attendance System

A complete AI Attendance System built with Python, OpenCV, Streamlit, and SQLite. This application uses the Haar Cascade model for face detection and the LBPH (Local Binary Patterns Histograms) algorithm for face recognition.

## Features
- **User Registration:** Easily register new users by capturing 50 samples of their face via webcam.
- **Model Training:** Dynamically train the LBPH Face Recognition model directly within the app on the collected dataset.
- **Real-Time Attendance:** Marks attendance automatically upon face recognition, with a 1-day cooldown per person to prevent duplicate entries.
- **Attendance Board:** View all recorded attendance separated by date, with options to download as CSV for easy sharing or auditing.
- **Database Backend:** Lightweight and persistent SQLite database to manage users securely.

## Folder Structure
```
face recognition/
├── app.py                # Main Streamlit Dashboard and UI Application
├── database.py           # SQLite Database Operations (Users & Attendance tables)
├── face_processor.py     # OpenCV Face Capturing, Training, and Recognizing Logic
├── requirements.txt      # Python Dependencies
├── dataset/              # Auto-created storing captured face samples
├── models/               # Auto-created storing the trained model (.yml)
├── attendance.db         # Auto-created SQLite Database holding data
└── README.md             # This instruction file
```

## Setup Instructions

**1. Install Virtual Environment (Optional but recommended)**
```bash
python -m venv venv
# Activate on Windows:
venv\Scripts\activate
# Activate on Mac/Linux:
source venv/bin/activate
```

**2. Install Dependencies**
```bash
pip install -r requirements.txt
```
*Note: Make sure `opencv-contrib-python` is installed, as standard `opencv-python` does not include the `cv2.face` module required for LBPH.*

**3. Run the Application**
```bash
streamlit run app.py
```

## How to use
1. Go to the **Register New User** tab on the sidebar.
2. Enter an ID (numeric or alphanumeric) and Full Name, then look into the camera to capture training facial data.
3. Access the **Train Model** tab and click `Start Training`.
4. Afterwards, go to the **Take Attendance** tab, start the camera, and it will recognize faces and automatically log them in the DB.
5. In **View Attendance Logs**, you can review attendance per date and download a CSV.
