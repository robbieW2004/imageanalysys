import cv2 as cv, numpy as np
rng = np.random.default_rng(0)
img = rng.integers(0, 255, (40, 50, 3), np.uint8)
g = img[..., 0]
v1 = rng.random(10).astype(np.float32)
out = {}
out["normalize1d"] = cv.normalize(v1, None, 0, 100, cv.NORM_MINMAX).shape
out["log1d"] = cv.log(v1).shape
out["sqrt1d"] = cv.sqrt(v1).shape
out["mean"] = cv.mean(g)
data = rng.random((30, 4)).astype(np.float32)
m, e, ev = cv.PCACompute2(data, np.empty(0))
out["pca"] = (m.shape, e.shape, ev.shape, cv.PCAProject(data, m, e).shape)
c, labels, centers = cv.kmeans(data, 3, None, (cv.TERM_CRITERIA_MAX_ITER, 10, 1), 1, cv.KMEANS_PP_CENTERS)
out["kmeans"] = (labels.shape, centers.shape)
r = cv.findContours((g > 128).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
out["findContours"] = (len(r), r[0][0].shape if r[0] else None)
out["imencode"] = cv.imencode(".png", g)[1].shape
out["split1"] = len(cv.split(g))
out["minMaxLoc2d"] = cv.minMaxLoc(g.astype(np.float32))
out["getDerivKernels"] = [k.shape for k in cv.getDerivKernels(1, 0, 3)]
out["cartToPolar"] = [a.shape for a in cv.cartToPolar(np.ones((4, 5), np.float32), np.ones((4, 5), np.float32))]
out["compareHist"] = cv.compareHist(cv.calcHist([img], [0, 1], None, [8, 8], [0, 256, 0, 256]), cv.calcHist([img], [0, 1], None, [8, 8], [0, 256, 0, 256]), cv.HISTCMP_CORREL)
out["calcHist2"] = cv.calcHist([img], [0, 1], None, [8, 8], [0, 256, 0, 256]).shape
out["dft"] = cv.dft(g.astype(np.float32), flags=cv.DFT_COMPLEX_OUTPUT).shape
out["mag"] = cv.magnitude(v1, v1).shape
out["threshold"] = cv.threshold(g, 100, 255, cv.THRESH_BINARY)[0]
out["getOptimalDFTSize"] = cv.getOptimalDFTSize(101)
out["spatialGradient"] = [a.shape for a in cv.spatialGradient(g)]
out["merge1"] = cv.merge([g, g, g]).shape
out["LUT"] = cv.LUT(img, np.arange(256, dtype=np.uint8)).shape
out["add_scalar"] = cv.add(g, 5).shape
for k, v in out.items():
    print(k, v)
