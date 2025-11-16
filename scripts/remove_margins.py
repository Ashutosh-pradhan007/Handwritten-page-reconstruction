# scripts/remove_margins.py
import os, glob, cv2, numpy as np

# IMPORTANT: your project root
BASE = r"C:\Users\ashut\major_project1"

DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "processed", "cropped_color")
os.makedirs(OUT, exist_ok=True)

EXTS = ('.png','.jpg','.jpeg','.tif','.tiff','.bmp')

def read(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def crop_to_content(img, padding=12):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = 255 - th  # ink as white
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    pts = cv2.findNonZero(mask)
    if pts is None:
        return None
    x,y,w,h = cv2.boundingRect(pts)
    h0,w0 = img.shape[:2]
    x0,y0 = max(0,x-padding), max(0,y-padding)
    x1,y1 = min(w0, x+w+padding), min(h0, y+h+padding)
    return img[y0:y1,x0:x1]

persons = sorted([d for d in glob.glob(os.path.join(DATA,"*")) if os.path.isdir(d)])
if not persons:
    print("[ERROR] No person folders found under:", DATA)
    raise SystemExit(1)

for p in persons:
    pname = os.path.basename(p)
    outp = os.path.join(OUT, pname)
    os.makedirs(outp, exist_ok=True)
    files = sorted([f for f in glob.glob(os.path.join(p,"*")) if os.path.splitext(f)[1].lower() in EXTS])
    print(f"Processing {pname}: {len(files)} files")
    for f in files:
        img = read(f)
        if img is None:
            print("  [WARN] Cannot read:", f)
            continue
        cropped = crop_to_content(img)
        name = os.path.splitext(os.path.basename(f))[0]
        out_file = os.path.join(outp, name + ".png")
        if cropped is None:
            cv2.imencode('.png', img)[1].tofile(out_file)
            print("  saved fallback (uncropped):", out_file)
        else:
            cv2.imencode('.png', cropped)[1].tofile(out_file)
            print("  saved cropped:", out_file)
print("Done. Cropped pages saved in:", OUT)
