import sys, os, numpy as np, cv2 as cv, xgboost as xgb
from itertools import compress
sys.path.insert(0, os.getcwd())
import skimage.data as d
from gui.sherloq_app.core import forensics as F
from gui.sherloq_app.core.utility import pad_image
img = cv.cvtColor(d.coffee(), cv.COLOR_RGB2BGR); gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
gray[200:330, 50:150] = cv.medianBlur(gray, 5)[200:330, 50:150]
b = xgb.Booster(); b.load_model("gui/models/median_b64.json")
# original median loop (get_features with the call order used by the widget)
def get_features(image, windows, levels):
    f = np.zeros(windows * levels * 8); idx = 0
    for w in range(windows):
        k = 2 * (w + 1) + 1; prev = image
        for _ in range(levels):
            filt = cv.medianBlur(prev, k); f[idx:idx + 8] = F.get_metrics(prev, filt); idx += 8; prev = filt
    return f
padded = pad_image(gray, 64); rows, cols = padded.shape
prob = np.zeros(((rows // 64) + 1, (cols // 64) + 1)); var = np.zeros_like(prob)
for i in range(0, rows, 64):
    for j in range(0, cols, 64):
        roi = padded[i:i + 64, j:j + 64]
        prob[i // 64, j // 64] = b.predict(xgb.DMatrix(np.reshape(get_features(roi, 4, 4), (1, 128))))[0]
        var[i // 64, j // 64] = np.var(roi)
p2, v2 = F.median_probability(gray, b)
print("median prob maxdiff", np.abs(prob - p2).max(), "var", np.abs(var - v2).max(), "| filtered blocks mean prob", prob[3:5, 1:2].mean().round(3), "rest", prob.mean().round(3))

# copy move: original inline pipeline
cm = img.copy(); cm[50:150, 350:470] = img[250:350, 100:220]
g = cv.cvtColor(cm, cv.COLOR_BGR2GRAY)
det = cv.BRISK_create(); kpts, desc = det.detectAndCompute(g, None)
resp = np.array([k.response for k in kpts]); strongest = (cv.normalize(resp, None, 0, 100, cv.NORM_MINMAX) >= 10).flatten()
kpts = list(compress(kpts, strongest)); desc = desc[strongest]
matches = cv.BFMatcher_create(cv.NORM_HAMMING, True).radiusMatch(desc, desc, 20 / 100 * 255)
matches = [m for s in matches for m in s]; matches = [m for m in matches if m.queryIdx != m.trainIdx]
k2, d2, total = F.detect_keypoints(g, 0, 10)
m2 = F.match_keypoints(d2, 20 / 100 * 255)
same_m = [(m.queryIdx, m.trainIdx) for m in matches] == [(m.queryIdx, m.trainIdx) for m in m2]
fm, cl = F.cluster_matches(k2, m2, g.shape, 0.15, 5)
print("copy move: keypoints", len(kpts) == len(k2), "matches identical", same_m, "| clusters", len(cl), "filtered matches", len(fm))
# original clustering loop, verbatim logic
min_dist = 0.15 * np.min(g.shape) / 2
ka = np.array([p.pt for p in kpts])
ds = np.linalg.norm([ka[m.queryIdx] - ka[m.trainIdx] for m in matches], axis=1)
matches = [m for i, m in enumerate(matches) if ds[i] > min_dist]
clusters = []
for i in range(len(matches)):
    m0 = matches[i]; d0 = ds[i]; q0, t0 = m0.queryIdx, m0.trainIdx; group = [m0]
    for j in range(i + 1, len(matches)):
        m1 = matches[j]; q1, t1 = m1.queryIdx, m1.trainIdx
        if q1 == t0 and t1 == q0: continue
        if np.abs(d0 - ds[j]) > min_dist: continue
        a0, b0, a1, b1 = (np.array(kpts[x].pt) for x in (q0, t0, q1, t1))
        aa, bb, ab, ba = (np.linalg.norm(u - v) for u, v in ((a0, a1), (b0, b1), (a0, b1), (b0, a1)))
        if not (0 < aa < min_dist and 0 < bb < min_dist or 0 < ab < min_dist and 0 < ba < min_dist): continue
        for gg in group:
            if gg.queryIdx == t1 and gg.trainIdx == q1: break
        else: group.append(m1)
    if len(group) >= 5: clusters.append(group)
print("original clusters", len(clusters))
for c in (2, 3):
    print(f"cluster>={c}: new", len(F.cluster_matches(k2, m2, g.shape, 0.15, c)[1]))
