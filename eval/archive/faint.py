import os; os.environ['QT_QPA_PLATFORM']='offscreen'
import cv2 as cv, numpy as np, glob, sys
sys.path.insert(0,'tests')
from test_hide import _photo
from PySide6.QtWidgets import QApplication
app=QApplication([])
from gui.sherloq_app.tools.hiding.methods import HideFaintWidget
ims=[('synth',_photo(10,(480,640)))]+[(os.path.basename(f),cv.resize(cv.imread(f),(1200,900),interpolation=cv.INTER_AREA)) for f in sorted(glob.glob(S+'/cam/real/*.jpg'))[::17]] if (S:='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad') else []
for n,im in ims:
    w=HideFaintWidget(None,im); w.kind.setCurrentIndex(1); w.text.setPlainText('faint')
    row=[]
    for a in (1,2,3,4,6,8):
        w.amp.setValue(a); w.run(); row.append(int(w.result.verify()[0]))
    print(n,row)
