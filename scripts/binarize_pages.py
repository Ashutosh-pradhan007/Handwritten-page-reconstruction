# scripts/binarize_pages.py
import os, glob, cv2, numpy as np

BASE = r"C:\Users\ashut\major_project1"
CROPPED = os.path.join(BASE, "processed", "cropped_color")   # input (from remove_margins)
OUT = os.path.join(BASE, "processed", "bin_full")            # output masks
os.makedirs(OUT, exist_ok=True)
EXTS = ('.png','.jpg','.jpeg','.tif','.tiff','.bmp')

def read(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def clahe_otsu(gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g = clahe.apply(gray)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return 255 - th   # ink -> 255 (white)

def adaptive(gray):
    return cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV,35,10)

def try_sauvola(gray):
    try:
        from skimage.filters import threshold_sauvola
        th = threshold_sauvola(gray, window_size=25)
        mask = (gray <= th).astype('uint8')*255
        return mask
    except Exception:
        return clahe_otsu(gray)

persons = sorted([d for d in glob.glob(os.path.join(CROPPED,"*")) if os.path.isdir(d)])
if not persons:
    print("[ERROR] No cropped pages found under:", CROPPED)
    raise SystemExit(1)

for p in persons:
    name = os.path.basename(p)
    outp = os.path.join(OUT, name); os.makedirs(outp, exist_ok=True)
    files = sorted([f for f in glob.glob(os.path.join(p,"*")) if os.path.splitext(f)[1].lower() in EXTS])
    print(f"Processing {name}: {len(files)} files")
    for f in files:
        img = read(f)
        if img is None:
            print("  [WARN] Cannot read:", f); continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = clahe_otsu(gray)
        frac = np.count_nonzero(mask) / mask.size
        # fallback heuristics
        if frac < 0.0005 or frac > 0.5:
            m2 = adaptive(gray)
            frac2 = np.count_nonzero(m2) / m2.size
            if 0.0005 < frac2 < 0.5:
                mask = m2
            else:
                mask = try_sauvola(gray)
        # small cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        out_name = os.path.splitext(os.path.basename(f))[0] + ".png"
        cv2.imencode('.png', mask)[1].tofile(os.path.join(outp, out_name))
        print("  saved:", os.path.join(outp, out_name))
print("Binarization complete. Masks in:", OUT)
