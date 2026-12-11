import cv2
import os
import numpy as np
from database import get_all_users

DATASET_DIR = "dataset"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "face_trained.yml")
# standard opencv haarcascade for frontal face
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def init_dirs():
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

def train_model():
    init_dirs()
    users = get_all_users() # returns list of tuples: (id, user_id, name)
    if not users:
        return False, "No users found in database. Please register users first."
        
    face_samples = []
    ids = []
    
    for db_id, user_id, name in users:
        user_dir = os.path.join(DATASET_DIR, str(user_id))
        if not os.path.exists(user_dir):
            continue
            
        for img_name in os.listdir(user_dir):
            img_path = os.path.join(user_dir, img_name)
            img_numpy = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img_numpy is None:
                continue
                
            face_samples.append(img_numpy)
            ids.append(db_id)
            
    if len(face_samples) == 0:
        return False, "No face samples found for training."
        
    try:
        # Require opencv-contrib-python to be installed
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(face_samples, np.array(ids))
        recognizer.write(MODEL_PATH)
        return True, "Model trained successfully with user data."
    except AttributeError:
        return False, "cv2.face not found. Make sure 'opencv-contrib-python' is installed!"
    except Exception as e:
        return False, f"An error occurred during training: {str(e)}"

def get_recognizer():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(MODEL_PATH)
        return recognizer
    except:
        return None

def get_db_id_to_user_map():
    users = get_all_users()
    # Mapped db_id -> (user_id, name)
    return {user[0]: (user[1], user[2]) for user in users}

def get_face_cascade():
    return cv2.CascadeClassifier(CASCADE_PATH)
