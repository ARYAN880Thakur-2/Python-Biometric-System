import sqlite3
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from skimage.filters import threshold_otsu
import requests
from skimage.metrics import structural_similarity as ssim
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw
import sounddevice as sd
import librosa
import soundfile as sf
from scipy.spatial.distance import cosine
import threading


# ============================================================
#                         SQL LOGIN SYSTEM
# ============================================================

def setup_database():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            password TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def register_user():
    print("\n===== REGISTER USER =====")
    user_id = input("Enter new User ID: ")
    password = input("Enter new Password: ")

    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
    if cursor.fetchone():
        print("User ID already exists!")
        conn.close()
        return

    cursor.execute("INSERT INTO users (user_id, password) VALUES (?, ?)", (user_id, password))
    conn.commit()
    conn.close()

    print("✔ User Registered Successfully!")


def login_user():
    print("\n===== LOGIN USER =====")
    user_id = input("Enter User ID: ")
    password = input("Enter Password: ")

    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("SELECT password FROM users WHERE user_id = ?", (user_id,))
    result = cursor.fetchone()
    conn.close()

    if result is None:
        print("User ID not found!")
    elif password == result[0]:
        print("✔ Login Successful!")
    else:
        print("Incorrect Password!")


# ============================================================
#                 FACE RECOGNITION SYSTEM
# ============================================================

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()
dataset_path = "faces_dataset"
os.makedirs(dataset_path, exist_ok=True)


def train_recognizer():
    faces, labels = [], []
    label_map = {}
    label_id = 0

    for person_name in os.listdir(dataset_path):
        folder = os.path.join(dataset_path, person_name)
        if not os.path.isdir(folder):
            continue

        label_map[label_id] = person_name

        for img_file in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, img_file), 0)
            if img is not None:
                faces.append(img)
                labels.append(label_id)

        label_id += 1

    if faces:
        recognizer.train(faces, np.array(labels))
        print("[INFO] Face recognizer trained.")
    else:
        print("[INFO] No training data found.")

    return label_map


def run_face_recognition():
    label_map = train_recognizer()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Webcam not found.")
        return

    print("\nPress 'q' to quit face recognition.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, 0)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y + h, x:x + w]

            if label_map:
                label, confidence = recognizer.predict(face)
                name = label_map.get(label, "Unknown")
                text = f"{name} ({int(confidence)})"
            else:
                text = "Face Detected"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, text, (x, y - 10), 0, 0.7, (0, 255, 0), 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()



# ============================================================
#               FINGERPRINT MINUTIAE ANALYSIS
# ============================================================

def fingerprint_process():
    url = input("\nEnter Fingerprint Image URL: ")

    try:
        data = requests.get(url).content
        img = cv2.imdecode(np.frombuffer(data, np.uint8), 0)
    except:
        print("Invalid URL!")
        return

    thresh = threshold_otsu(img)
    binary = img < thresh
    skeleton = skeletonize(binary).astype(np.uint8)

    ridge_endings = []
    bifurcations = []

    def count_neighbors(x, y, skel):
        return np.sum(skel[y - 1:y + 2, x - 1:x + 2]) - skel[y, x]

    h, w = skeleton.shape

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if skeleton[y, x] == 1:
                neighbors = count_neighbors(x, y, skeleton)
                if neighbors == 1:
                    ridge_endings.append((x, y))
                elif neighbors >= 3:
                    bifurcations.append((x, y))

    print("\nRidge Endings:", len(ridge_endings))
    print("Bifurcations:", len(bifurcations))

    plt.imshow(skeleton, cmap="gray")
    for x, y in ridge_endings:
        plt.plot(x, y, "ro", markersize=2)
    for x, y in bifurcations:
        plt.plot(x, y, "bo", markersize=2)
    plt.title("Fingerprint Minutiae")
    plt.show()



# ============================================================
#              SIGNATURE VERIFICATION SYSTEM
# ============================================================

ENROLLED_SIGNATURE = None   # global


def signature_gui():
    global ENROLLED_SIGNATURE

    def clear_canvas():
        nonlocal image, draw
        canvas.delete("all")
        image = Image.new("L", (400, 200), "white")
        draw = ImageDraw.Draw(image)

    def start(event):
        canvas.oldx = event.x
        canvas.oldy = event.y

    def draw_sig(event):
        x, y = event.x, event.y
        canvas.create_line(canvas.oldx, canvas.oldy, x, y, width=4)
        draw.line([canvas.oldx, canvas.oldy, x, y], fill="black", width=4)
        canvas.oldx = x
        canvas.oldy = y

    def enroll():
        nonlocal image
        ENROLLED_SIGNATURE = np.array(image)
        messagebox.showinfo("Success", "Signature Enrolled!")

    def authenticate():
        nonlocal image
        if ENROLLED_SIGNATURE is None:
            messagebox.showerror("Error", "Enroll first!")
            return

        curr = np.array(image)
        en = cv2.resize(ENROLLED_SIGNATURE, (300, 150))
        cu = cv2.resize(curr, (300, 150))

        similarity = ssim(en, cu)

        if similarity > 0.60:
            messagebox.showinfo("Match", f"Signature Verified ({similarity:.2f})")
        else:
            messagebox.showerror("Fail", f"Signature Mismatch ({similarity:.2f})")

    root = tk.Tk()
    root.title("Signature Verification")

    canvas = tk.Canvas(root, width=400, height=200, bg="white")
    canvas.pack()

    image = Image.new("L", (400, 200), "white")
    draw = ImageDraw.Draw(image)

    canvas.bind("<Button-1>", start)
    canvas.bind("<B1-Motion>", draw_sig)

    tk.Button(root, text="Enroll", command=enroll).pack(side="left", padx=5)
    tk.Button(root, text="Verify", command=authenticate).pack(side="left", padx=5)
    tk.Button(root, text="Clear", command=clear_canvas).pack(side="left", padx=5)
    tk.Button(root, text="Quit", command=root.destroy).pack(side="left", padx=5)

    root.mainloop()



# ============================================================
#                 VOICE AUTHENTICATION SYSTEM
# ============================================================

def record_voice(filename, duration=5, sr=22050):
    print("Recording...")
    recording = sd.rec(int(duration * sr), sr, 1)
    sd.wait()
    sf.write(filename, recording, sr)
    print("Saved:", filename)


def extract_features(file):
    audio, sr = librosa.load(file, sr=22050)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
    return np.mean(mfcc, axis=1)


def voice_auth():
    while True:
        print("\n1. Enroll Voice\n2. Authenticate\n3. Back")
        c = input("Choice: ")

        if c == "1":
            record_voice("enrolled.wav")
            print("Enrolled!")

        elif c == "2":
            try:
                enrolled = extract_features("enrolled.wav")
            except:
                print("Enroll first!")
                continue

            record_voice("test.wav")
            test = extract_features("test.wav")

            score = 1 - cosine(enrolled, test)
            print("Similarity:", score)

            if score > 0.75:
                print("✔ Verified!")
            else:
                print("❌ Not Verified!")

        elif c == "3":
            break



# ============================================================
#                 MAIN PROJECT MENU
# ============================================================

def main_menu():
    setup_database()

    while True:
        print("\n===============================")
        print("  BIOMETRIC SECURITY SYSTEM")
        print("===============================")
        print("1. SQL User Login System")
        print("2. Face Recognition System")
        print("3. Fingerprint Analysis")
        print("4. Signature Verification GUI")
        print("5. Voice Authentication System")
        print("6. Exit")

        choice = input("Enter choice: ")

        if choice == "1":
            sub = input("\n1. Register\n2. Login\nChoose: ")
            if sub == "1":
                register_user()
            else:
                login_user()

        elif choice == "2":
            run_face_recognition()

        elif choice == "3":
            fingerprint_process()

        elif choice == "4":
            threading.Thread(target=signature_gui).start()

        elif choice == "5":
            voice_auth()

        elif choice == "6":
            print("Exiting...")
            break

        else:
            print("Invalid choice!")


if __name__ == "__main__":
    main_menu()
