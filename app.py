import streamlit as st
import cv2
import pandas as pd # 1. Add this at the top
import numpy as np
import os
from datetime import datetime
from database import init_db, add_user, mark_attendance as db_mark_attendance, get_attendance_logs
from face_processor import train_model, get_recognizer, get_db_id_to_user_map, get_face_cascade, DATASET_DIR, init_dirs

# Initialize DB and Dataset directories 
init_db()
init_dirs()

def mark_attendance(name):

    
    if not os.path.exists('attendance.csv'):
        with open('attendance.csv', 'w') as f:
            f.write('Name,Date,Time')  
            
    with open('attendance.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
            
        # This prevents duplicate entries for the same person in one session
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            dString = now.strftime('%d-%m-%Y')
            f.writelines(f'\n{name},{dString},{dtString}')



st.set_page_config(page_title="AI Face Attendance", page_icon="🧑‍🏫", layout="wide")

st.title("🧑‍🏫 AI Attendance System using Face Recognition")

menu = ["Take Attendance", "Register New User", "Train Model", "View Attendance Logs"]
choice = st.sidebar.selectbox("Navigation", menu)

if choice == "Register New User":
    st.header("Register New User")
    st.write("Enter your ID and Name, and then gaze into the camera to capture samples.")
    
    with st.form("registration_form"):
        user_id = st.text_input("Enter Unique ID (e.g., Roll No / Emp ID)")
        name = st.text_input("Enter Full Name")
        submit = st.form_submit_button("Start Face Capture")
        
    if submit:
        if not user_id or not name:
            st.error("Please enter both ID and Name.")
        else:
            success = add_user(user_id, name)
            if not success:
                st.error("User ID already exists! Please use a different ID.")
            else:
                st.info("Starting face capture... Please look directly at the camera.")
                user_dir = os.path.join(DATASET_DIR, str(user_id))
                os.makedirs(user_dir, exist_ok=True)
                
                # Using st.image loop instead of cv2.imshow for Streamlit compatibility
                cap = cv2.VideoCapture(0)
                face_cascade = get_face_cascade()
                
                count = 0
                max_samples = 50
                
                frame_placeholder = st.empty()
                progress_bar = st.progress(0)
                
                while count < max_samples:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to access camera.")
                        break
                        
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(100, 100))
                    
                    display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    for (x, y, w, h) in faces:
                        count += 1
                        face_img = gray[y:y+h, x:x+w]
                        cv2.imwrite(os.path.join(user_dir, f"{count}.jpg"), face_img)
                        
                        # Draw rectangle on display frame
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                        cv2.putText(display_frame, f"Capturing: {count}/{max_samples}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        
                        progress_bar.progress(count / max_samples)
                        
                    # Show frame
                    frame_placeholder.image(display_frame, channels="RGB")
                    
                cap.release()
                frame_placeholder.empty()
                progress_bar.empty()
                
                if count >= max_samples:
                    st.success(f"Successfully registered user: {name} (ID: {user_id}).")
                    st.info("Please go to 'Train Model' to update the recognition system.")

elif choice == "Train Model":
    st.header("Train Recognition Model")
    st.write("Train the AI model using the captured face data. You must do this after registering a new user.")
    
    if st.button("Start Training"):
        with st.spinner("Training model... This might take a moment."):
            success, msg = train_model()
            if success:
                st.success(msg)
            else:
                st.error(msg)
                
elif choice == "Take Attendance":
    st.header("Real-Time Auto Attendance")
    st.write("Start the camera to begin automatically marking attendance when a registered face is recognized.")
    
    col1, col2 = st.columns(2)
    start = col1.button("Start Camera")
    stop = col2.button("Stop Camera")
    
    frame_placeholder = st.empty()
    status_placeholder = st.empty()
    
    # We use session state to control camera runtime
    if start:
        st.session_state['run_cam'] = True
    if stop:
        st.session_state['run_cam'] = False
        
    if st.session_state.get('run_cam', False):
        recognizer = get_recognizer()
        if recognizer is None:
            st.error("Model not trained yet! Please register users and train the model first.")
            st.session_state['run_cam'] = False
        else:
            face_cascade = get_face_cascade()
            id_map = get_db_id_to_user_map()
            
            cap = cv2.VideoCapture(0)
            session_marked = set()
            
            while cap.isOpened() and st.session_state.get('run_cam', False):
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to access camera.")
                    break
                    
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(100, 100))
                
                display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                for (x, y, w, h) in faces:
                    face_roi = gray[y:y+h, x:x+w]
                    
                    label_id, confidence = recognizer.predict(face_roi)
                    
                    # Assuming distance confidence lower is better, usually < 85 is acceptable for LBPH
                    if confidence < 85:  
                        user_info = id_map.get(label_id)
                        if user_info:
                            user_id, user_name = user_info
                            name_text = f"{user_name} ({confidence:.0f})"
                            color = (0, 255, 0)
                            
                            if user_id not in session_marked:
                                success, t_str = db_mark_attendance(user_id, user_name)
                                mark_attendance(user_name) # Call newly added CSV logger
                                if success:
                                    status_placeholder.success(f"✅ Attendance marked for {user_name} at {t_str}")
                                else:
                                    status_placeholder.info(f"ℹ️ {user_name} has already been marked present today.")
                                session_marked.add(user_id)
                        else:
                            name_text = "Unknown"
                            color = (255, 0, 0)
                    else:
                        name_text = "Unknown"
                        color = (255, 0, 0)
                        
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(display_frame, name_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    
                frame_placeholder.image(display_frame, channels="RGB")
                
            cap.release()

elif choice == "View Attendance Logs":
    st.header("Attendance Records")
    st.write("View the attendance logs or filter by specific dates.")
    
    filter_date = st.date_input("Select Date", datetime.today())
    date_str = filter_date.strftime("%Y-%m-%d")
    
    df = get_attendance_logs(date_str)
    
    if len(df) > 0:
        st.dataframe(df, use_container_width=True)
        
        # CSV Export Option
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Data as CSV",
            data=csv,
            file_name=f"attendance_{date_str}.csv",
            mime="text/csv"
        )
    else:
        st.info("No attendance records found for the selected date.")

# 2. Add this at the bottom of the script
st.divider() 
st.subheader("Attendance Records")

try:
    df = pd.read_csv("attendance.csv")
    st.table(df) # This shows the list of names and times
except:
    st.info("No attendance records found yet. Start the camera to begin.")