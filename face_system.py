import cv2
import numpy as np
import pickle
import os
import time
from deepface import DeepFace
from scipy.spatial.distance import cosine
from mtcnn import MTCNN

# --- KONFIGURASI ---
DATABASE_FILE = "face_database_modern.pkl"
THRESHOLD = 0.40
SKIP_FRAMES = 5 

class FaceSystemOptimized:
    def __init__(self):
        print(" [1/4] Loading MTCNN Detector...")
        self.detector = MTCNN() 
        
        print(" [2/4] Loading DeepFace VGG-Face...")
        try:
            # Pemanasan model agar tidak lag saat pertama kali jalan
            dummy = np.zeros((224, 224, 3), dtype=np.uint8)
            DeepFace.represent(img_path=dummy, model_name="VGG-Face", detector_backend="skip", enforce_detection=False)
        except: pass

        print(" [3/4] Loading Database...")
        self.db = self.load_database()
        
        self.temp_emb = None 
        print(f" Siap! {len(self.db)} wajah terdaftar di memory.")

    def load_database(self):
        if os.path.exists(DATABASE_FILE):
            try:
                with open(DATABASE_FILE, 'rb') as f: return pickle.load(f)
            except: return {}
        return {}

    def save_database(self):
        with open(DATABASE_FILE, 'wb') as f: 
            pickle.dump(self.db, f)
        print("Database berhasil diperbarui dan disimpan.")

    def train_from_dataset(self, dataset_path="dataset"):
        """Fungsi untuk melatih wajah dari folder dataset secara otomatis"""
        print(f"\n[*] Memulai Training dari folder: {dataset_path}")
        if not os.path.exists(dataset_path):
            print(f"Error: Folder '{dataset_path}' tidak ditemukan!")
            return

        for person_name in os.listdir(dataset_path):
            person_dir = os.path.join(dataset_path, person_name)
            
            if os.path.isdir(person_dir):
                # Cari file gambar di dalam folder
                images = [i for i in os.listdir(person_dir) if i.lower().endswith(('.png', '.jpg', '.jpeg'))]
                
                if len(images) > 0:
                    img_path = os.path.join(person_dir, images[0])
                    print(f" > Memproses wajah: {person_name}...")
                    
                    try:
                        # Menggunakan MTCNN untuk ekstraksi wajah dari foto dataset agar akurat
                        results = DeepFace.represent(
                            img_path=img_path,
                            model_name="VGG-Face",
                            enforce_detection=True,
                            detector_backend="mtcnn" 
                        )
                        self.db[person_name] = results[0]["embedding"]
                    except Exception as e:
                        print(f"   ! Gagal scan folder {person_name}: Wajah tidak jelas/tidak ditemukan.")

        self.save_database()
        print(f"[*] Training Selesai! Total {len(self.db)} identitas siap digunakan.\n")

    def get_embedding(self, face_roi):
        results = DeepFace.represent(
            img_path=face_roi, 
            model_name="VGG-Face", 
            detector_backend="skip",
            enforce_detection=False,
            align=True
        )
        return results[0]["embedding"]

    def find_match(self, embedding):
        min_dist = float('inf')
        identity = "Unknown"
        for name, db_emb in self.db.items():
            dist = cosine(embedding, db_emb)
            if dist < min_dist:
                min_dist = dist
                if dist < THRESHOLD: identity = name
        return identity, min_dist

    def run(self):
        cap = cv2.VideoCapture(0)
        frame_count = 0
        detected_faces = [] 
        register_mode = False
        
        print("\n=== SYSTEM RUNNING ===")
        print("[L] : List Semua Nama Terdaftar")
        print("[R] : Daftar Wajah Baru (Kamera)")
        print("[Q] : Keluar")

        while True:
            ret, frame = cap.read()
            if not ret: break

            frame = cv2.flip(frame, 1)
            display_frame = frame.copy() 

            # --- LOGIC DETEKSI (Jalan setiap X frame) ---
            if frame_count % SKIP_FRAMES == 0:
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                
                raw_faces = self.detector.detect_faces(rgb_small)
                detected_faces = [] 

                for face in raw_faces:
                    x, y, w, h = face['box']
                    x, y, w, h = x*4, y*4, w*4, h*4 # Kembali ke ukuran asli
                    
                    face_data = {"box": (x, y, w, h), "color": (255, 255, 0), "label": "..."}
                    face_roi = frame[y:y+h, x:x+w]
                    
                    if face_roi.size > 0:
                        try:
                            emb = self.get_embedding(face_roi)
                            if register_mode:
                                face_data["color"] = (255, 0, 255)
                                face_data["label"] = "READY TO SAVE"
                                self.temp_emb = emb 
                            else:
                                name, dist = self.find_match(emb)
                                if name != "Unknown":
                                    accuracy = int((1 - dist) * 100)
                                    face_data["color"] = (0, 255, 0)
                                    face_data["label"] = f"{name} ({accuracy}%)"
                                else:
                                    face_data["color"] = (0, 0, 255)
                                    face_data["label"] = "Unknown"
                        except: pass
                    detected_faces.append(face_data)

            # --- VISUALISASI ---
            for face in detected_faces:
                x, y, w, h = face["box"]
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), face["color"], 2)
                cv2.putText(display_frame, face["label"], (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, face["color"], 2)

            if register_mode:
                cv2.putText(display_frame, "MODE DAFTAR: 'S' SAVE | 'C' CANCEL", (10, 30), 0, 0.7, (255, 0, 255), 2)
            
            cv2.imshow('Face Recognition System', display_frame)
            frame_count += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            
            # Lihat list nama
            if key == ord('l'):
                print(f"\n[LIST] Nama Terdaftar: {list(self.db.keys())}")
            
            # Masuk mode pendaftaran
            if key == ord('r'): 
                register_mode = True
            
            if register_mode:
                if key == ord('s') and self.temp_emb is not None:
                    name = input("Masukkan Nama untuk wajah ini: ")
                    self.db[name] = self.temp_emb
                    self.save_database()
                    register_mode = False
                elif key == ord('c'):
                    register_mode = False

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = FaceSystemOptimized()
    
    # --- AUTO TRAIN DARI DATASET FOLDER ---
    # Jika Anda ingin selalu update tiap kali run, biarkan baris ini:
    #app.train_from_dataset("dataset") 
    
    app.run()