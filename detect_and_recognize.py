# detect_and_recognize.py
# Usage:
#   python detect_and_recognize.py --mode lbph --image test_images/group1.jpg
#   python detect_and_recognize.py --mode facenet --webcam
import argparse, cv2, json, os, numpy as np
from pathlib import Path

HAAR_PATH = Path("haarcascades/haarcascade_frontalface_default.xml")
LBPH_MODEL = "lbph_model.yml"
LABELS_FILE = "labels.json"

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["lbph","facenet"], default="lbph")
parser.add_argument("--image", type=str, help="Path to image")
parser.add_argument("--webcam", action="store_true", help="Open webcam")
parser.add_argument("--thresh", type=float, default=0.5, help="threshold for face embedding match (facenet)")
args = parser.parse_args()

cascade = cv2.CascadeClassifier(str(HAAR_PATH))
if not cascade or cascade.empty():
    raise RuntimeError("Could not load Haar cascade at " + str(HAAR_PATH))

# --- LBPH mode setup ---
lbph = None
labels = {}
if args.mode=="lbph":
    if Path(LBPH_MODEL).exists() and Path(LABELS_FILE).exists():
        try:
            lbph = cv2.face.LBPHFaceRecognizer_create()
            lbph.read(LBPH_MODEL)
            with open(LABELS_FILE,"r") as f: labels = json.load(f)
            labels = {int(k):v for k,v in labels.items()}
            print("Loaded LBPH model and labels:", labels)
        except Exception as e:
            print("LBPH load error:", e)
            lbph = None
    else:
        print("LBPH model or labels not found. Run train_lbph.py first.")

# --- FaceNet mode setup (optional) ---
if args.mode=="facenet":
    try:
        from facenet_pytorch import InceptionResnetV1
        import torch
        model = InceptionResnetV1(pretrained='vggface2').eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        print("Loaded Facenet model on", device)
        # load gallery embeddings if exist
        gallery = {}
        if Path("embeddings.npy").exists() and Path("embeddings_meta.json").exists():
            embs = np.load("embeddings.npy")
            with open("embeddings_meta.json","r") as f: meta = json.load(f)
            gallery = {"embeddings":embs, "meta":meta}
            print("Loaded gallery with", len(meta), "items")
    except Exception as e:
        raise RuntimeError("facenet_pytorch required for facenet mode. Install with 'pip install facenet-pytorch torch torchvision'. Error: "+str(e))

def detect_faces(gray):
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60,60))
    return faces

def recognize_face_lbph(face_gray):
    if lbph is None:
        return ("unknown", 0.0)
    resized = cv2.resize(face_gray, (160,160))
    label, conf = lbph.predict(resized)  # lower conf -> better for LBPH
    name = labels.get(label, "unknown")
    return name, conf

def embed_face_facenet(face_rgb):
    # face_rgb is HxWx3 uint8
    import torch
    from facenet_pytorch import fixed_image_standardization
    from torchvision import transforms
    p = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((160,160)),
        transforms.ToTensor(),
        fixed_image_standardization
    ])
    img_t = p(face_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model(img_t).cpu().numpy()[0]
    # normalize
    emb = emb / np.linalg.norm(emb)
    return emb

def find_top_match(emb, gallery, topk=3):
    embs = gallery["embeddings"]
    sims = np.dot(embs, emb)
    idx = np.argsort(-sims)[:topk]
    return [(gallery["meta"][int(i)], float(sims[int(i)])) for i in idx]

def annotate_and_show(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    for (x,y,w,h) in faces:
        face_gray = gray[y:y+h, x:x+w]
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        if args.mode=="lbph":
            name, conf = recognize_face_lbph(face_gray)
            text = f"{name} ({conf:.1f})"
            cv2.putText(frame, text, (x,y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
        else:
            face_rgb = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
            emb = embed_face_facenet(face_rgb)
            if "embeddings" in gallery:
                top = find_top_match(emb, gallery, topk=1)[0]
                name, sim = top
                text = f"{name} ({sim:.2f})"
            else:
                text = "face"
            cv2.putText(frame, text, (x,y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
    cv2.imshow("Face Detection & Recognition", frame)

def process_image(path):
    img = cv2.imread(path)
    if img is None:
        print("Can't read", path); return
    annotate_and_show(img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return
    while True:
        ret, frame = cap.read()
        if not ret: break
        annotate_and_show(frame)
        key = cv2.waitKey(1) & 0xFF
        if key==27: break  # ESC
    cap.release()
    cv2.destroyAllWindows()

if args.image:
    process_image(args.image)
elif args.webcam:
    run_webcam()
else:
    print("Provide --image or --webcam")
