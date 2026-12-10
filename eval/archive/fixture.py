import sys, numpy as np, cv2
sys.path.insert(0, sys.argv[1])
from np_tf.noiseprint import genNoiseprint
img = cv2.imread("screenshots/7_tampering.png", cv2.IMREAD_GRAYSCALE)[300:364, 600:664].astype(np.float32) / 255
np.savez_compressed("tests/data/noiseprint_ref.npz", img=img,
                    qf75=genNoiseprint(img, 75), qf101=genNoiseprint(img, 101))
