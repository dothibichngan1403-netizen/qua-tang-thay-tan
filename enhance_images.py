"""
enhance_images.py
Tự động khử nhiễu hạt nhẹ, cân bằng tương phản cục bộ dịu (CLAHE),
nâng độ phân giải 2x (Lanczos + làm mịn viền) cho ảnh chiều rộng < 1000px,
và tăng sắc nét biên tự nhiên (Unsharp Mask) cho toàn bộ ảnh trong assets/images/.
"""
import os
import sys
import subprocess

os.environ["PYTHONUTF8"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def ensure_packages():
    required = [
        ("PIL", "pillow"),
        ("cv2", "opencv-python-headless"),
        ("numpy", "numpy"),
    ]
    for mod, pkg in required:
        try:
            __import__(mod)
        except ImportError:
            print(f"[INFO] Installing missing package: {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


ensure_packages()

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance


def enhance_single_image(img_path: str):
    # Read with PIL to handle unicode paths safely
    pil_img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = pil_img.size

    # Convert RGB -> BGR for OpenCV
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 1. Gentle denoising (preserve natural skin texture & fine edges)
    # Use lighter strength for graphics/clean images and moderate for older photos
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, h=4.5, hColor=4.5, templateWindowSize=7, searchWindowSize=21)

    # 2. Gentle CLAHE on L channel in LAB color space (removes old-photo haze naturally)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    # Blend 55% original L + 45% CLAHE L for soft, natural skin tones
    l_blended = cv2.addWeighted(l_ch, 0.55, l_clahe, 0.45, 0)
    lab_merged = cv2.merge((l_blended, a_ch, b_ch))
    bgr_clahe = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)

    # Convert back to PIL RGB
    pil_enhanced = Image.fromarray(cv2.cvtColor(bgr_clahe, cv2.COLOR_BGR2RGB))

    # 3. Upscale 2x using Lanczos if width < 1000px + gentle edge smoothing to prevent pixelation
    upscaled = False
    if orig_w < 1000:
        new_w, new_h = orig_w * 2, orig_h * 2
        pil_enhanced = pil_enhanced.resize((new_w, new_h), Image.Resampling.LANCZOS)
        # Very subtle bilateral edge smoothing after upscale
        bgr_up = cv2.cvtColor(np.array(pil_enhanced), cv2.COLOR_RGB2BGR)
        bgr_smooth = cv2.bilateralFilter(bgr_up, d=5, sigmaColor=18, sigmaSpace=18)
        bgr_mix = cv2.addWeighted(bgr_up, 0.65, bgr_smooth, 0.35, 0)
        pil_enhanced = Image.fromarray(cv2.cvtColor(bgr_mix, cv2.COLOR_BGR2RGB))
        upscaled = True

    # 4. Gentle Unsharp Mask (natural facial features, smile & clothing clarity)
    pil_enhanced = pil_enhanced.filter(ImageFilter.UnsharpMask(radius=1.3, percent=115, threshold=4))

    # Subtle warmth / color polish (very mild)
    pil_enhanced = ImageEnhance.Color(pil_enhanced).enhance(1.04)
    pil_enhanced = ImageEnhance.Contrast(pil_enhanced).enhance(1.03)

    # Save high quality optimized JPEG
    final_w, final_h = pil_enhanced.size
    pil_enhanced.save(img_path, format="JPEG", quality=92, optimize=True, progressive=True)
    return (orig_w, orig_h), (final_w, final_h), upscaled


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_dir = os.path.join(base_dir, "assets", "images")
    if not os.path.isdir(img_dir):
        print(f"[ERROR] Directory not found: {img_dir}")
        sys.exit(1)

    exts = (".jpg", ".jpeg", ".png", ".webp")
    files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(exts)])
    print(f"=== ENHANCING {len(files)} IMAGES IN {img_dir} ===")
    for fname in files:
        fpath = os.path.join(img_dir, fname)
        try:
            old_sz, new_sz, up = enhance_single_image(fpath)
            tag = " [2x Lanczos]" if up else ""
            fsize_kb = os.path.getsize(fpath) / 1024
            print(f"  OK: {fname:30s} {old_sz[0]}x{old_sz[1]} -> {new_sz[0]}x{new_sz[1]}{tag} ({fsize_kb:.1f} KB)")
        except Exception as e:
            print(f"  FAIL: {fname}: {e}")
    print("=== DONE ===")


if __name__ == "__main__":
    main()
