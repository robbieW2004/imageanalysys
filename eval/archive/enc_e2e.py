import os, sys, io, numpy as np
sys.path.insert(0, os.getcwd()); os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
from PIL import Image
app = QApplication([])
from gui.sherloq_app.core import encoder as E
from gui.sherloq_app.tools.evidence.encoder import EncoderWidget
S = sys.argv[1]; lib = f"{S}/enc_lib.json"
if os.path.exists(lib): os.remove(lib)
import skimage.data as d
img = Image.fromarray(d.astronaut())
img.save(f"{S}/enc_ref.jpg", quality=85, optimize=True, progressive=True)
Image.fromarray(d.coffee()).save(f"{S}/enc_q.jpg", quality=85, optimize=True, progressive=True)
img.save(f"{S}/enc_other.jpg", quality=92)
E.add_reference("Pillow q85 progressive (my export script)", f"{S}/enc_ref.jpg", lib)
E.add_reference("Pillow q92 default", f"{S}/enc_other.jpg", lib)
w = EncoderWidget(f"{S}/enc_q.jpg", library_path=lib)
for r in range(w.match_table.rowCount()):
    print(" | ".join(w.match_table.item(r, c).text() for c in range(3)))
w.resize(1200, 650); w.show(); app.processEvents(); w.grab().save(f"{S}/encoder.png")
