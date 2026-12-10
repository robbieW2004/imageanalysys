import sys, os, numpy as np, cv2
sys.path.insert(0, os.getcwd())
from gui.noiseprint.noiseprint import genNoiseprint
out = sys.argv[1]
big = cv2.imread("screenshots/7_tampering.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
small = cv2.resize(big, (640, 480)).astype(np.float32)
print("big", big.shape, big.size > 1050000)
refs = {"small": small, "big": big}
for qf in (51, 75, 90, 101):
    refs[f"small_{qf}"] = genNoiseprint(small, qf)
refs["big_90"] = genNoiseprint(big, 90)
np.savez(out, **refs)
