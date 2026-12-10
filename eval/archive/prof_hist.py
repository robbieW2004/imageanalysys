import sys, cProfile, pstats, cv2 as cv, time
sys.path.insert(0, ".")
from gui.sherloq_app.core import history as H
img = cv.imread(sys.argv[1])
t = time.perf_counter()
cProfile.run("H.reconstruct(img, sys.argv[1])" if hasattr(H, "reconstruct") else "None", "/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad/hist.prof")
print("total", time.perf_counter() - t)
pstats.Stats("/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad/hist.prof").sort_stats("cumtime").print_stats(25)
