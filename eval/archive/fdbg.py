import sys; sys.path.insert(0,'tests')
import cv2 as cv, numpy as np
from test_hide import _photo
from gui.sherloq_app.core import hide as H, hidden_codes as HC
img=_photo(10,(480,640)); img[40:200,40:200]=cv.GaussianBlur(img[40:200,40:200],(0,0),6)
print(H.flat_windows(img,H.qr_mask('faint',3).shape,5,6))
o,pos,dec=H.faint_qr(img,'faint',3,6); print(pos,dec)
print(H.verify_codes(o,'faint'))
