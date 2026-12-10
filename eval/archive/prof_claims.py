import sys, cProfile, pstats, cv2 as cv, time
sys.path.insert(0, ".")
from gui.sherloq_app.core import claims as C
img = cv.imread(sys.argv[1])
cProfile.run("C.assess(img, sys.argv[1])", sys.argv[2])
pstats.Stats(sys.argv[2]).sort_stats("cumtime").print_stats(30)
