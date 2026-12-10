import numpy as np, cv2 as cv, skimage.data as d, sys
sys.path.insert(0, sys.argv[1]); from dimple_lib import camera_jpeg
img = cv.cvtColor(d.astronaut(), cv.COLOR_RGB2BGR)
for mode in ("dctfloor", "dctceil", "round"):
    for q in (75, 90, 98):
        j = camera_jpeg(img, q, mode).astype(np.float32).mean(2)
        r = j - (cv.blur(j, (3, 3)) * 9 - j) / 8
        r = np.clip(r, -4, 4)
        p = r.reshape(64, 8, 64, 8).mean((0, 2))
        print(mode, q, np.round(p[:3, :3], 2).tolist(), "others sd", round(float(np.delete(p.ravel(), 0).std()), 3))
