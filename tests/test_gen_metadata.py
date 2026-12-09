import gzip
import io
import json

import numpy as np
from PIL import Image, PngImagePlugin

from gui.sherloq_app.core import gen_metadata as G

A1111 = (
    "photo of a man on a bench\n"
    "Negative prompt: blurry, lowres\n"
    "Steps: 30, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 1234, Size: 512x768, Model hash: 6ce0161689, "
    'Model: v1-5-pruned-emaonly, Denoising strength: 0.45, Mask blur: 4, Lora hashes: "a: 1f, b: 2e", '
    "ADetailer model: face_yolov8n.pt, Version: v1.6.0"
)


def png(size=(512, 768), mode="RGB", text=None, pixels=None):
    arr = pixels if pixels is not None else np.full((size[1], size[0], len(mode)), 90, np.uint8)
    info = PngImagePlugin.PngInfo()
    for k, v in (text or {}).items():
        info.add_text(k, v)
    b = io.BytesIO()
    Image.fromarray(arr, mode).save(b, "PNG", pnginfo=info)
    return b.getvalue()


def sev(rep):
    return {f[0] for f in rep.findings}


def test_nothing_on_plain_files():
    rep = G.analyse(png())
    assert rep.tool is None and rep.findings == []


def test_a1111_infotext():
    a = G.parse_a1111(A1111)
    assert a["Prompt"] == "photo of a man on a bench" and a["Negative prompt"] == "blurry, lowres"
    assert a["Seed"] == "1234" and a["Lora hashes"] == "a: 1f, b: 2e"
    rep = G.analyse(png(text={"parameters": A1111}))
    assert rep.tool.startswith("AUTOMATIC1111")
    assert any(o.startswith("image to image") for o in rep.operations) and "inpainting" in rep.operations
    assert G.FACE in sev(rep) and G.EDITED in sev(rep)
    assert any(f[1] == "Size" for f in rep.findings)  # 512x768 as generated
    small = G.analyse(png(size=(256, 384), text={"parameters": A1111}))
    assert any(f[1] == "Size differs" and f[0] == G.EDITED for f in small.findings)


def test_a1111_in_jpeg_user_comment():
    exif = Image.Exif()
    comment = b"UNICODE\x00" + A1111.encode("utf_16_be")
    exif.get_ifd(0x8769)[0x9286] = comment
    b = io.BytesIO()
    Image.fromarray(np.full((768, 512, 3), 90, np.uint8)).save(b, "JPEG", exif=exif.tobytes())
    rep = G.analyse(b.getvalue())
    assert rep.tool.startswith("AUTOMATIC1111") and rep.fields["Seed"] == "1234"
    assert G.user_comment(b"UNICODE\x00" + "ab".encode("utf_16_le")) == "ab"


def test_comfyui_graph_with_face_swap_and_camera_exif():
    graph = {
        "3": {"class_type": "KSampler", "inputs": {"seed": 7, "steps": 20, "cfg": 6.5, "sampler_name": "euler",
                                                   "scheduler": "normal", "denoise": 0.6, "positive": ["6", 0],
                                                   "negative": ["7", 0], "model": ["4", 0], "latent_image": ["12", 0]}},
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "real.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a politician shaking hands", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "cartoon", "clip": ["4", 1]}},
        "10": {"class_type": "LoadImage", "inputs": {"image": "press_photo.jpg"}},
        "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["4", 2]}},
        "15": {"class_type": "ReActorFaceSwap", "inputs": {"input_image": ["3", 0], "source_image": ["10", 0]}},
    }  # fmt: skip
    rep = G.analyse(png(text={"prompt": json.dumps(graph)}), exif={"make": "Canon", "model": "Canon EOS R5"})
    assert rep.tool == "ComfyUI"
    assert rep.fields["Prompt"] == "a politician shaking hands" and rep.fields["Negative prompt"] == "cartoon"
    assert rep.fields["Seed"] == 7 and rep.inputs == ["press_photo.jpg"]
    assert "real.safetensors (ckpt_name)" in rep.models
    assert rep.severity == G.FACE
    assert G.INCONSISTENT in sev(rep)


def test_comfyui_workflow_only():
    wf = {"nodes": [{"type": "LoadImage", "widgets_values": ["x.png", "image"]},
                    {"type": "CheckpointLoaderSimple", "widgets_values": ["m.safetensors"]},
                    {"type": "VAEEncodeForInpaint", "widgets_values": [6]}]}  # fmt: skip
    rep = G.analyse(png(text={"workflow": json.dumps(wf)}))
    assert rep.tool == "ComfyUI" and rep.inputs == ["x.png"] and "m.safetensors" in rep.models
    assert "inpainting" in rep.operations


def test_invokeai_novelai_midjourney():
    inv = {"positive_prompt": "castle", "seed": 5, "model": {"name": "sdxl"}, "generation_mode": "sdxl_img2img",
           "width": 512, "height": 768}  # fmt: skip
    rep = G.analyse(png(text={"invokeai_metadata": json.dumps(inv)}))
    assert rep.tool == "InvokeAI" and rep.fields["Prompt"] == "castle" and "sdxl" in rep.models
    assert "image to image" in rep.operations
    nai = {"Software": "NovelAI", "Source": "NovelAI Diffusion V3", "Description": "fox",
           "Comment": json.dumps({"uc": "bad", "seed": 9, "steps": 28, "scale": 5, "width": 512, "height": 768})}  # fmt: skip
    rep = G.analyse(png(text=nai))
    assert rep.tool == "NovelAI" and rep.fields["Seed"] == 9 and rep.fields["Negative prompt"] == "bad"
    mj = {"Description": "a red fox in snow --ar 2:3 --v 6 Job ID: 0e1b6c8a-1234-4abc-9def-0123456789ab"}
    rep = G.analyse(png(text=mj))
    assert rep.tool == "Midjourney" and rep.fields["Prompt"].startswith("a red fox")


def _reference_embed(rgba, text, mode, compressed):
    """Independent port of the stealth-pnginfo extension's writer loop (x outer, y inner)."""
    sig = f"stealth_{'png' if mode == 'alpha' else 'rgb'}{'info' if not compressed else 'comp'}"
    param = gzip.compress(text.encode()) if compressed else text.encode()
    bits = "".join(format(b, "08b") for b in sig.encode()) + format(len(param) * 8, "032b")
    bits += "".join(format(b, "08b") for b in param)
    out = rgba.copy()
    h, w = out.shape[:2]
    i = 0
    for x in range(w):
        for y in range(h):
            if i >= len(bits):
                return out
            if mode == "alpha":
                out[y, x, 3] = (out[y, x, 3] & 0xFE) | int(bits[i])
                i += 1
            else:
                for c in range(3):
                    if i + c < len(bits):
                        out[y, x, c] = (out[y, x, c] & 0xFE) | int(bits[i + c])
                i += 3
    return out


def test_stealth_pnginfo_all_modes():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (120, 90, 4), dtype=np.uint8)
    for mode in ("alpha", "rgb"):
        for comp in (True, False):
            ref = _reference_embed(base if mode == "alpha" else base[..., :3].copy(), A1111, mode, comp)
            ours = G.embed_stealth(base if mode == "alpha" else base[..., :3].copy(), A1111, mode, comp)
            assert np.array_equal(ref, ours)
            sig, text = G.stealth_read(ref)
            assert text == A1111 and sig.startswith(f"stealth_{'png' if mode == 'alpha' else 'rgb'}")
            rep = G.analyse(png(mode="RGBA" if mode == "alpha" else "RGB", pixels=ref))
            assert rep.stealth == sig and rep.fields["Seed"] == "1234"
    assert G.stealth_read(base) is None
