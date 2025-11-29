# train_lbph.py
# Train an LBPH face recognizer from images stored in dataset/<person>/*.jpg
import cv2, os
import numpy as np
from pathlib import Path

DATA_DIR = Path("dataset")
HAAR_PATH = Path("haarcascades/haarcascade_frontalface_default.xml")
MODEL_OUT = "lbph_model.yml"
LABELS_OUT = "labels.json"

def collect_faces():
    cascade = cv2.CascadeClassifier(str(HAAR_PATH))
    X = []  # face images (grayscale)
    y = []  # labels ints
    label_map = {}
    cur_label = 0
    for person_dir in sorted(DATA_DIR.iterdir()):
        if not person_dir.is_dir(): continue
        name = person_dir.name
        print("Processing", name)
        label_map[cur_label] = name
        for img_path in person_dir.glob("*.*"):
            img = cv2.imread(str(img_path))
            if img is None:
                print("  Can't read", img_path); continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(50,50))
            if len(faces)==0:
                # fallback: use center crop as face
                h,w = gray.shape
                crop = gray[h//4:3*h//4, w//4:3*w//4]
                face_img = cv2.resize(crop, (160,160))
                X.append(face_img); y.append(cur_label)
                continue
            for (x,y0,w0,h0) in faces:
                face = gray[y0:y0+h0, x:x+w0]
                face = cv2.resize(face, (160,160))
                X.append(face); y.append(cur_label)
        cur_label += 1
    return X, y, label_map

def train():
    X, y, labels = collect_faces()
    if len(X)==0:
        print("No faces found in dataset/ — add images in dataset/<person>/*.jpg")
        return
    print("Training LBPH on", len(X), "faces, labels:", labels)
    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(np.array(X), np.array(y))
    model.write(MODEL_OUT)
    import json
    with open(LABELS_OUT,"w") as f:
        json.dump(labels, f)
    print("Saved model to", MODEL_OUT, "and labels to", LABELS_OUT)

if __name__ == "__main__":
    train()
