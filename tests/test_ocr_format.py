"""Quick test to inspect PaddleOCR v3.6 output format."""
import sys
sys.path.insert(0, "/home/shruti/Documents/railway_doc_ai")

import numpy as np
import cv2

# Create test image
img = np.ones((200, 600, 3), dtype=np.uint8) * 255
cv2.putText(img, "Railway Accident Report 2024", (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
cv2.putText(img, "Test Document Page 1", (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
cv2.imwrite("/tmp/test_ocr.png", img)

from paddleocr import PaddleOCR

ocr = PaddleOCR(lang="en")

# Test predict method
print("=== predict() method ===")
for result in ocr.predict("/tmp/test_ocr.png"):
    print("Keys:", list(result.keys()))
    print()
    for key in result.keys():
        val = result[key]
        t = type(val).__name__
        if isinstance(val, np.ndarray):
            print(f"  {key}: ndarray shape={val.shape} dtype={val.dtype}")
            if val.ndim <= 2 and val.size < 50:
                print(f"    value: {val}")
        elif isinstance(val, list):
            print(f"  {key}: list len={len(val)}")
            for i, item in enumerate(val[:3]):
                if isinstance(item, np.ndarray):
                    print(f"    [{i}]: ndarray shape={item.shape}")
                    print(f"         value: {item}")
                else:
                    print(f"    [{i}]: {item}")
        else:
            r = repr(val)
            if len(r) > 200:
                r = r[:200] + "..."
            print(f"  {key}: ({t}) {r}")

# Also test ocr() legacy method
print("\n=== ocr() legacy method ===")
result2 = ocr.ocr("/tmp/test_ocr.png")
print("Type:", type(result2))
if isinstance(result2, list):
    print("Length:", len(result2))
    for i, item in enumerate(result2[:2]):
        print(f"  [{i}] type={type(item).__name__}")
        if isinstance(item, dict):
            print(f"      keys: {list(item.keys())}")
        elif isinstance(item, list):
            print(f"      len={len(item)}")
            for j, sub in enumerate(item[:2]):
                print(f"      [{j}] {sub}")
