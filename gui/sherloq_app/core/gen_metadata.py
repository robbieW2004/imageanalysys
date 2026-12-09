"""Generator metadata: the settings that image generation tools store in their output.

Local diffusion front ends save the full generation recipe with every image,
and many copies keep it:

* AUTOMATIC1111 web UI, Forge and SD.Next: a PNG text chunk ``parameters``
  (EXIF UserComment in JPEG and WebP) with the prompt, ``Negative prompt:``
  and a last line of ``key: value`` pairs (steps, sampler, CFG scale, seed,
  size, model hash, denoising strength, hires upscale, extensions)
* ComfyUI: PNG text chunks ``prompt`` (the executed node graph) and
  ``workflow`` (the editor graph); every node with its inputs: models, LoRAs,
  seeds, prompts, and the file names of the images it loaded
* InvokeAI: ``invokeai_metadata`` (older ``sd-metadata`` and ``Dream``)
* NovelAI: ``Software``, ``Source``, ``Description`` and a JSON ``Comment``
* Fooocus and SwarmUI: JSON in ``parameters``
* Midjourney: the prompt with its ``--`` options and a ``Job ID`` in the
  description
* stealth pnginfo (NovelAI and the stealth-pnginfo extension for the web UI
  and ComfyUI): the same text hidden in the least significant bits of the
  alpha channel (or of R, G and B), column by column, after the signature
  ``stealth_pnginfo``, ``stealth_pngcomp``, ``stealth_rgbinfo`` or
  ``stealth_rgbcomp`` and a 32 bit length; the ``comp`` variants are gzip
  compressed. Image hosts that strip text chunks keep these pixels.

Besides naming the generator, the recipe says how the image was made: from a
loaded image (img2img, with its file name), by inpainting a masked region,
with face swap or face restoration nodes, with control images, upscaled; and
whether the image still has the size it was generated at.

No Qt dependency.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from dataclasses import dataclass, field

import numpy as np

GENERATED, FACE, EDITED, INCONSISTENT, INFO = "generated", "face edit", "edited", "inconsistent", "info"
SEVERITY_ORDER = (FACE, GENERATED, INCONSISTENT, EDITED, INFO)

# the regular expression of the web UI's infotext parser (modules/infotext_utils.py)
RE_PARAM = re.compile(r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)')
RE_SIZE = re.compile(r"^(\d+)x(\d+)$")
STEALTH_SIGNATURES = ("stealth_pnginfo", "stealth_pngcomp", "stealth_rgbinfo", "stealth_rgbcomp")
FACE_NODES = ("reactor", "faceswap", "face_swap", "instantid", "pulid", "faceid", "facedetailer", "roop",
              "faceanalysis", "facerestore", "face_restore", "inswapper", "photomaker")  # fmt: skip
TEXT_KEYS = ("parameters", "prompt", "workflow", "invokeai_metadata", "invokeai_graph", "sd-metadata", "Dream",
             "Comment", "Description", "Software", "Source", "Title", "Generation time", "fooocus_scheme",
             "sui_image_params", "comment", "UserComment", "ImageDescription", "Make", "Model", "Artist",
             "XMP description", "XMP UserComment", "XMP CreatorTool")  # fmt: skip


@dataclass
class GenReport:
    tool: str | None = None
    fields: dict = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)  # images the recipe loaded
    operations: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # where the recipe was found
    texts: dict = field(default_factory=dict)  # raw text fields seen
    findings: list[tuple[str, str, str]] = field(default_factory=list)  # severity, title, detail
    stealth: str | None = None

    def add(self, severity, title, detail):
        self.findings.append((severity, title, detail))

    @property
    def severity(self) -> str | None:
        found = {f[0] for f in self.findings}
        return next((s for s in SEVERITY_ORDER if s in found), None)


# text fields -----------------------------------------------------------------


def user_comment(raw) -> str:
    """EXIF UserComment: 8 byte character code, then the text (UTF-16 of either byte order for UNICODE)."""
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return ""
    code, body = bytes(raw[:8]), bytes(raw[8:])
    if code.startswith(b"UNICODE"):
        if len(body) >= 2:
            even = body[0::2].count(0)
            odd = body[1::2].count(0)
            enc = "utf_16_be" if even >= odd else "utf_16_le"
            return body.decode(enc, "replace").rstrip("\x00")
        return ""
    if code.startswith(b"ASCII") or code == b"\x00" * 8:
        return body.decode("utf-8", "replace").rstrip("\x00 ")
    return bytes(raw).decode("utf-8", "replace").rstrip("\x00 ")


def text_fields(data: bytes) -> dict:
    """Every text field a generator may use: PNG text chunks, EXIF, JPEG comment and XMP."""
    from PIL import Image

    out: dict = {}
    try:
        im = Image.open(io.BytesIO(data))
    except Exception:  # noqa: BLE001
        return out
    for k, v in (im.info or {}).items():
        if isinstance(v, bytes) and k in ("comment",):
            v = v.decode("utf-8", "replace")
        if isinstance(v, str) and v.strip():
            out[str(k)] = v
    if hasattr(im, "text"):
        try:
            for k, v in im.text.items():
                out.setdefault(str(k), v)
        except Exception:  # noqa: BLE001
            pass
    try:
        exif = im.getexif()
        for tag, key in ((0x010E, "ImageDescription"), (0x010F, "Make"), (0x0110, "Model"), (0x0131, "Software"), (0x013B, "Artist")):
            v = exif.get(tag)
            if isinstance(v, bytes):
                v = v.decode("utf-8", "replace")
            if isinstance(v, str) and v.strip("\x00 "):
                out.setdefault(key, v.strip("\x00 "))
        uc = exif.get_ifd(0x8769).get(0x9286)
        uc = user_comment(uc)
        if uc.strip():
            out["UserComment"] = uc
    except Exception:  # noqa: BLE001
        pass
    if b"<x:xmpmeta" in data or b"xmpmeta" in data[:200000]:
        from gui.sherloq_app.core import xmp_history

        for pk in xmp_history.find_packets(data)[:2]:
            for key, name in (("dc:description", "XMP description"), ("exif:UserComment", "XMP UserComment"), ("xmp:CreatorTool", "XMP CreatorTool")):
                v = pk.props.get(key)
                if isinstance(v, list):
                    v = next((x for x in v if isinstance(x, str)), None)
                if isinstance(v, str) and v.strip():
                    out.setdefault(name, v)
    return out


# stealth pnginfo -------------------------------------------------------------


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    n = len(bits) // 8 * 8
    return np.packbits(bits[:n].astype(np.uint8)).tobytes()


def stealth_read(rgba: np.ndarray) -> tuple[str, str] | None:
    """Text stored by stealth pnginfo: (signature, text) or None.

    ``rgba`` is H x W x 3 or 4 in RGB(A) order. Bits run down each column, then
    to the next column, most significant bit first."""
    if rgba.ndim != 3 or rgba.shape[2] < 3:
        return None
    streams = []
    if rgba.shape[2] == 4:
        streams.append(("png", (rgba[..., 3].T.reshape(-1) & 1)))
    streams.append(("rgb", (rgba[..., :3].transpose(1, 0, 2).reshape(-1) & 1)))
    for mode, bits in streams:
        sig = _bits_to_bytes(bits[:120]).decode("latin-1")
        if sig not in STEALTH_SIGNATURES or not sig.startswith(f"stealth_{mode}"):
            continue
        length = int.from_bytes(_bits_to_bytes(bits[120:152]), "big")
        if length <= 0 or 152 + length > len(bits):
            return sig, ""
        payload = _bits_to_bytes(bits[152 : 152 + length])
        if sig.endswith("comp"):
            try:
                payload = gzip.decompress(payload)
            except (OSError, EOFError):
                return sig, ""
        return sig, payload.decode("utf-8", "replace")
    return None


# parsers ---------------------------------------------------------------------


def parse_a1111(text: str) -> dict | None:
    """The web UI's infotext: prompt lines, 'Negative prompt:' lines, then key: value pairs."""
    *lines, last = text.strip().split("\n")
    if len(RE_PARAM.findall(last)) < 3:
        return None
    prompt, neg, in_neg = [], [], False
    for ln in lines:
        s = ln.strip()
        if s.startswith("Negative prompt:"):
            in_neg = True
            s = s[16:].strip()
        (neg if in_neg else prompt).append(s)
    res = {"Prompt": "\n".join(prompt).strip(), "Negative prompt": "\n".join(neg).strip()}
    for k, v in RE_PARAM.findall(last):
        v = v.strip()
        if v.startswith('"') and v.endswith('"'):
            v = v[1:-1].replace('\\"', '"')
        res[k.strip()] = v
    return res


def _resolve_text(graph: dict, ref, depth=0) -> str | None:
    """Follow a link of a ComfyUI API graph back to the first node with a text prompt."""
    if depth > 12 or not (isinstance(ref, list) and ref and str(ref[0]) in graph):
        return None
    node = graph[str(ref[0])]
    inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
    for key in ("text", "text_g", "prompt", "positive", "string", "text_l"):
        v = inputs.get(key)
        if isinstance(v, str):
            return v
    for key in ("conditioning", "conditioning_1", "positive", "text", "clip_conditioning", "conditioning_to"):
        v = inputs.get(key)
        if isinstance(v, list):
            t = _resolve_text(graph, v, depth + 1)
            if t is not None:
                return t
    return None


def parse_comfy_prompt(graph: dict) -> dict:
    """A ComfyUI API graph: {id: {class_type, inputs}}."""
    res: dict = {"models": [], "inputs": [], "nodes": []}
    for nid, node in sorted(graph.items(), key=lambda kv: (len(str(kv[0])), str(kv[0]))):
        if not isinstance(node, dict):
            continue
        ct = str(node.get("class_type", ""))
        res["nodes"].append(ct)
        inp = node.get("inputs", {}) or {}
        for k, v in inp.items():
            if isinstance(v, list):
                continue
            kl = k.lower()
            if kl in ("seed", "noise_seed") and "seed" not in res:
                res["seed"] = v
            elif kl in ("steps", "cfg", "sampler_name", "scheduler", "denoise", "guidance") and kl not in res:
                res[kl] = v
            elif kl in ("width", "height") and "latent" in ct.lower() and kl not in res:
                res[kl] = v
            elif kl.endswith("_name") and isinstance(v, str) and kl not in ("sampler_name", "filename_prefix"):
                res["models"].append(f"{v} ({k})")
        if ct.startswith("LoadImage") or ct in ("ImageLoader", "LoadImageFromUrl", "Image Load"):
            img = inp.get("image") or inp.get("image_path") or inp.get("url")
            if isinstance(img, str):
                res["inputs"].append(img + (" (mask)" if "Mask" in ct else ""))
        if ct in ("KSampler", "KSamplerAdvanced", "SamplerCustom", "CFGGuider", "SamplerCustomAdvanced"):
            for key, name in (("positive", "Prompt"), ("negative", "Negative prompt")):
                if name not in res and isinstance(inp.get(key), list):
                    t = _resolve_text(graph, inp[key])
                    if t is not None:
                        res[name] = t
        if ct in ("BasicGuider",) and "Prompt" not in res and isinstance(inp.get("conditioning"), list):
            t = _resolve_text(graph, inp["conditioning"])
            if t is not None:
                res["Prompt"] = t
    if "Prompt" not in res:
        texts = [n["inputs"]["text"] for n in graph.values()
                 if isinstance(n, dict) and isinstance(n.get("inputs", {}).get("text"), str)]
        if texts:
            res["Prompt"] = texts[0]
    return res


def parse_comfy_workflow(wf: dict) -> dict:
    """The editor graph, used when the API graph is missing: node types and loaded files."""
    res: dict = {"models": [], "inputs": [], "nodes": []}
    for node in wf.get("nodes", []) or []:
        if not isinstance(node, dict):
            continue
        t = str(node.get("type", ""))
        res["nodes"].append(t)
        w = node.get("widgets_values")
        if t.startswith("LoadImage") and isinstance(w, list) and w and isinstance(w[0], str):
            res["inputs"].append(w[0])
        if isinstance(w, list):
            res["models"] += [x for x in w if isinstance(x, str) and re.search(r"\.(safetensors|ckpt|pt|pth|bin|gguf|onnx)$", x)]
    return res


def _json(text: str):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


# analysis --------------------------------------------------------------------


def _flags_from_nodes(nodes: list[str]) -> list[str]:
    low = [n.lower() for n in nodes]
    ops = []
    if any("inpaint" in n or n == "setlatentnoisemask" or "loadimagemask" in n for n in low):
        ops.append("inpainting")
    if any(any(f in n for f in FACE_NODES) for n in low):
        ops.append("face swap or face restoration (" + ", ".join(sorted({n for n in nodes if any(f in n.lower() for f in FACE_NODES)})) + ")")
    if any("controlnet" in n for n in low):
        ops.append("control image (ControlNet)")
    if any("ipadapter" in n for n in low):
        ops.append("image prompt (IP-Adapter)")
    if any("upscale" in n for n in low):
        ops.append("upscaling")
    if any(n in ("vaeencode", "vaeencodetiled") for n in low):
        ops.append("image to image (VAE encode of a loaded image)")
    return ops


def _set(rep: GenReport, d: dict, keys: dict):
    for src, dst in keys.items():
        if src in d and d[src] not in (None, "", []):
            rep.fields.setdefault(dst, d[src])


def analyse(data: bytes, image: np.ndarray | None = None, exif: dict | None = None) -> GenReport:
    """Find and decode the generation recipe of an image file.

    ``image`` (BGR or BGRA as decoded, any size) gives the actual dimensions;
    when it is None the file is decoded here. ``exif``: make and model from
    ``history.file_facts`` for the camera contradiction."""
    rep = GenReport()
    texts = text_fields(data)
    rep.texts = {k: v for k, v in texts.items() if k in TEXT_KEYS or k.lower() in ("parameters", "prompt", "workflow")}
    size = None
    rgba = None
    if data.startswith(b"\x89PNG"):
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as im:
                size = im.size
                if im.mode in ("RGBA", "RGB", "LA", "P", "L"):
                    rgba = np.asarray(im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB"))
        except Exception:  # noqa: BLE001
            rgba = None
    if image is not None:
        size = (image.shape[1], image.shape[0])
    elif size is None:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as im:
                size = im.size
        except Exception:  # noqa: BLE001
            size = None
    if rgba is not None:
        st = stealth_read(rgba)
        if st is not None:
            sig, text = st
            rep.stealth = sig
            where = "alpha channel" if "png" in sig else "R, G and B"
            rep.sources.append(f"stealth pnginfo in the lowest bits of the {where} ({sig})")
            rep.add(GENERATED, "Hidden generation data",
                    f"Signature {sig} in the least significant bits of the {where}: the recipe survives hosts that "
                    "strip text chunks." + ("" if text else " The payload could not be read (damaged or truncated)."))
            if text:
                texts.setdefault("stealth", text)
                j = _json(text)
                if isinstance(j, dict):  # NovelAI: the text chunks as JSON
                    for k, v in j.items():
                        if isinstance(v, str):
                            texts.setdefault(k, v)
                        elif k == "Comment" and isinstance(v, dict):
                            texts.setdefault("Comment", json.dumps(v))
                else:
                    texts.setdefault("parameters", text)
                rep.texts["stealth"] = text

    # 1. AUTOMATIC1111 style infotext (PNG parameters, EXIF UserComment, JPEG comment) -----------
    for key in ("parameters", "UserComment", "comment", "XMP UserComment", "stealth"):
        t = texts.get(key)
        if not t:
            continue
        j = _json(t) if t.lstrip().startswith("{") else None
        if isinstance(j, dict):
            if "sui_image_params" in j:
                rep.tool = "SwarmUI"
                p = j["sui_image_params"]
                _set(rep, p, {"prompt": "Prompt", "negativeprompt": "Negative prompt", "seed": "Seed", "steps": "Steps",
                              "cfgscale": "CFG scale", "model": "Model", "width": "Width", "height": "Height",
                              "initimagecreativity": "Init image creativity"})
            else:
                rep.tool = rep.tool or ("Fooocus" if texts.get("fooocus_scheme") or "Fooocus" in t or "base_model" in j else "JSON parameters")
                _set(rep, j, {"prompt": "Prompt", "Prompt": "Prompt", "negative_prompt": "Negative prompt",
                              "Negative Prompt": "Negative prompt", "seed": "Seed", "Seed": "Seed", "steps": "Steps",
                              "base_model": "Model", "Base Model": "Model", "sampler": "Sampler", "resolution": "Size",
                              "Resolution": "Size", "version": "Version", "Version": "Version"})
            rep.sources.append(f"JSON in {key}")
            break
        a = parse_a1111(t)
        if a is not None:
            rep.tool = "AUTOMATIC1111 web UI or compatible (Forge, SD.Next)"
            ver = a.get("Version", "")
            if ver.startswith("f") and "forge" not in rep.tool.lower():
                rep.tool = "Stable Diffusion WebUI Forge"
            rep.fields.update({k: v for k, v in a.items() if v})
            rep.sources.append(f"infotext in {key}")
            if "Denoising strength" in a and "Hires upscale" not in a and "Hires resize-1" not in a:
                rep.operations.append(f"image to image (denoising strength {a['Denoising strength']})")
            if "Mask blur" in a or "Inpaint area" in a or "Masked content" in a:
                rep.operations.append("inpainting")
            face = [k for k in a if any(f in k.lower() for f in ("adetailer", "reactor", "face restoration", "roop", "faceid"))]
            if face:
                rep.operations.append("face swap or face restoration (" + ", ".join(sorted({k.split(" ")[0] for k in face})) + ")")
            if any(k.startswith("ControlNet") for k in a):
                rep.operations.append("control image (ControlNet)")
            if "Hires upscale" in a or "Hires resize-1" in a:
                rep.operations.append("hires fix upscaling")
            for k in ("Model", "Model hash", "VAE", "Lora hashes", "TI hashes"):
                if a.get(k):
                    rep.models.append(f"{a[k]} ({k})")
            break

    # 2. ComfyUI --------------------------------------------------------------------------------
    graph = _json(texts.get("prompt", "")) if texts.get("prompt", "").lstrip().startswith("{") else None
    wf = _json(texts.get("workflow", "")) if texts.get("workflow", "").lstrip().startswith("{") else None
    for key in ("Make", "Model", "ImageDescription", "UserComment"):  # ComfyUI WebP and some savers: "prompt:{...}"
        v = texts.get(key, "")
        m = re.match(r"\s*(prompt|workflow)\s*:\s*(\{.*)", v, re.S)
        if m:
            j = _json(m.group(2))
            if m.group(1) == "prompt" and graph is None:
                graph = j
            elif wf is None:
                wf = j
    if isinstance(graph, dict) and any(isinstance(n, dict) and "class_type" in n for n in graph.values()):
        c = parse_comfy_prompt(graph)
        rep.tool = "ComfyUI"
        rep.sources.append("node graph in prompt" + (" and workflow" if wf else ""))
        _set(rep, c, {"Prompt": "Prompt", "Negative prompt": "Negative prompt", "seed": "Seed", "steps": "Steps",
                      "cfg": "CFG scale", "guidance": "Guidance", "sampler_name": "Sampler", "scheduler": "Scheduler",
                      "denoise": "Denoise", "width": "Width", "height": "Height"})
        rep.models += c["models"]
        rep.inputs += c["inputs"]
        rep.operations += _flags_from_nodes(c["nodes"])
        rep.fields["Nodes"] = len(c["nodes"])
    elif isinstance(wf, dict) and isinstance(wf.get("nodes"), list):
        c = parse_comfy_workflow(wf)
        rep.tool = "ComfyUI"
        rep.sources.append("editor graph in workflow")
        rep.models += c["models"]
        rep.inputs += c["inputs"]
        rep.operations += _flags_from_nodes(c["nodes"])
        rep.fields["Nodes"] = len(c["nodes"])

    # 3. InvokeAI -------------------------------------------------------------------------------
    inv = _json(texts.get("invokeai_metadata", "")) or _json(texts.get("sd-metadata", ""))
    if isinstance(inv, dict):
        rep.tool = "InvokeAI"
        rep.sources.append("invokeai_metadata" if "invokeai_metadata" in texts else "sd-metadata")
        img = inv.get("image") if isinstance(inv.get("image"), dict) else {}
        flat = {**inv, **img}
        _set(rep, flat, {"positive_prompt": "Prompt", "prompt": "Prompt", "negative_prompt": "Negative prompt",
                         "seed": "Seed", "steps": "Steps", "cfg_scale": "CFG scale", "scheduler": "Scheduler",
                         "sampler": "Sampler", "width": "Width", "height": "Height", "generation_mode": "Mode",
                         "type": "Mode", "strength": "Denoise", "app_version": "Version"})
        model = flat.get("model")
        if isinstance(model, dict):
            model = model.get("name") or model.get("model_name")
        if isinstance(model, str):
            rep.models.append(model)
        mode = str(flat.get("generation_mode") or flat.get("type") or "").lower()
        if "inpaint" in mode or "canvas" in mode or "outpaint" in mode:
            rep.operations.append(f"inpainting ({mode})")
        elif "img2img" in mode:
            rep.operations.append("image to image")
        if isinstance(flat.get("init_image"), str):
            rep.inputs.append(flat["init_image"])
        if isinstance(flat.get("prompt"), list) and "Prompt" not in rep.fields:
            rep.fields["Prompt"] = "; ".join(str(p.get("prompt", p)) if isinstance(p, dict) else str(p) for p in flat["prompt"])
    elif texts.get("Dream"):
        rep.tool = "InvokeAI (Dream)"
        rep.fields.setdefault("Prompt", texts["Dream"])
        rep.sources.append("Dream")

    # 4. NovelAI --------------------------------------------------------------------------------
    if texts.get("Software", "").strip() == "NovelAI" or "NovelAI" in texts.get("Source", ""):
        rep.tool = "NovelAI"
        rep.sources.append("Software, Source and Comment")
        if texts.get("Description"):
            rep.fields.setdefault("Prompt", texts["Description"])
        if texts.get("Source"):
            rep.models.append(texts["Source"])
        com = _json(texts.get("Comment", ""))
        if isinstance(com, dict):
            _set(rep, com, {"prompt": "Prompt", "uc": "Negative prompt", "seed": "Seed", "steps": "Steps",
                            "scale": "CFG scale", "sampler": "Sampler", "width": "Width", "height": "Height",
                            "strength": "Denoise", "request_type": "Mode"})
            rt = str(com.get("request_type", ""))
            if "img2img" in rt.lower():
                rep.operations.append("image to image")
            if "Inpaint" in rt:
                rep.operations.append("inpainting")

    # 5. Midjourney -----------------------------------------------------------------------------
    for key in ("Description", "XMP description", "ImageDescription"):
        t = texts.get(key, "")
        m = re.search(r"Job ID:\s*([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", t, re.I)
        if m:
            rep.tool = rep.tool or "Midjourney"
            rep.fields.setdefault("Prompt", t[: m.start()].strip())
            rep.fields.setdefault("Job ID", m.group(1))
            rep.sources.append(f"{key} with a Job ID")
            if re.search(r"https?://\S+\.(?:png|jpe?g|webp)", t, re.I):
                rep.operations.append("image prompt (reference image URL)")
            break

    # findings ---------------------------------------------------------------------------------
    rep.operations = list(dict.fromkeys(rep.operations))
    rep.models = list(dict.fromkeys(rep.models))
    if rep.tool is None:
        if rep.stealth is None:
            return rep
        rep.tool = "unknown (stealth pnginfo only)"
    rep.add(GENERATED, "Generator", f"Generation settings of {rep.tool} found in " + "; ".join(dict.fromkeys(rep.sources)) + ".")
    for op in rep.operations:
        if op.startswith("face"):
            rep.add(FACE, "Face edit", f"The recipe uses {op}: a face in the result may come from another image.")
        elif op.startswith(("image to image", "inpainting")):
            rep.add(EDITED, "Made from an existing image",
                    f"The recipe uses {op}" + (f" with {', '.join(rep.inputs)}" if rep.inputs else "")
                    + ": parts of the result come from that image.")
        else:
            rep.add(INFO, "Operation", op[0].upper() + op[1:] + ".")
    if rep.inputs and not any(op.startswith(("image to image", "inpainting")) for op in rep.operations):
        rep.add(INFO, "Loaded images", "The recipe loaded " + ", ".join(rep.inputs) + ".")
    want = None
    if "Size" in rep.fields and RE_SIZE.match(str(rep.fields["Size"])):
        w, h = map(int, RE_SIZE.match(str(rep.fields["Size"])).groups())
        k = rep.fields.get("Hires upscale")
        hr = RE_SIZE.match(str(rep.fields.get("Hires resize-1", "")) + "x" + str(rep.fields.get("Hires resize-2", "")))
        if hr and hr.group(1) != "0":
            w, h = int(hr.group(1)), int(hr.group(2))
        elif k:
            try:
                w, h = int(w * float(k)), int(h * float(k))
            except ValueError:
                pass
        want = (w, h)
    elif "Width" in rep.fields and "Height" in rep.fields:
        try:
            want = (int(rep.fields["Width"]), int(rep.fields["Height"]))
        except (TypeError, ValueError):
            want = None
    if want and size:
        if abs(size[0] - want[0]) > 8 or abs(size[1] - want[1]) > 8:
            upscaled = any("upscal" in op for op in rep.operations)
            rep.add(INFO if upscaled or rep.tool == "ComfyUI" else EDITED, "Size differs",
                    f"Generated at {want[0]}x{want[1]}, the image is {size[0]}x{size[1]}: "
                    + ("the graph also upscales, scales or composes images." if upscaled or rep.tool == "ComfyUI"
                       else "cropped, resized or composed after generation."))
        else:
            rep.add(INFO, "Size", f"The image still has the generated size {want[0]}x{want[1]}.")
    camera = " ".join(v for v in ((exif or {}).get("make"), (exif or {}).get("model")) if v)
    if camera and not any(camera in str(v) for v in texts.values() if v is not texts.get("Make")):
        rep.add(INCONSISTENT, "Camera named", f"The EXIF names a camera ({camera}) in a generated image: metadata "
                "copied in to make it look like a photo, or a photo used as the start image.")
    return rep


def check_file(path: str, image: np.ndarray | None = None, exif: dict | None = None) -> GenReport:
    with open(path, "rb") as f:
        data = f.read()
    if exif is None:
        from gui.sherloq_app.core.history import file_facts

        exif = file_facts(path)
    return analyse(data, image, exif)


def summary_lines(rep: GenReport) -> list[str]:
    if rep.tool is None:
        return ["No generation settings found (none written, or stripped: absence proves nothing)."]
    out = [f"Generator: {rep.tool}"]
    for k, v in rep.fields.items():
        s = str(v)
        out.append(f"{k}: {s[:300]}" + ("..." if len(s) > 300 else ""))
    if rep.models:
        out.append("Models: " + "; ".join(rep.models))
    if rep.inputs:
        out.append("Loaded images: " + "; ".join(rep.inputs))
    for sev, title, detail in rep.findings:
        out.append(f"[{sev}] {title}: {detail}")
    return out


def embed_stealth(rgba: np.ndarray, text: str, mode: str = "alpha", compressed: bool = True) -> np.ndarray:
    """Write text the way stealth pnginfo does (for tests and evaluation). ``rgba`` in RGB(A) order."""
    sig = f"stealth_{'png' if mode == 'alpha' else 'rgb'}{'comp' if compressed else 'info'}".encode()
    payload = gzip.compress(text.encode()) if compressed else text.encode()
    bits = np.unpackbits(np.frombuffer(sig + (len(payload) * 8).to_bytes(4, "big") + payload, np.uint8))
    out = rgba.copy()
    if mode == "alpha":
        if out.shape[2] == 3:
            out = np.dstack([out, np.full(out.shape[:2], 255, np.uint8)])
        col = out[..., 3].T.reshape(-1).copy()
        if len(bits) > len(col):
            raise ValueError("image too small")
        col[: len(bits)] = (col[: len(bits)] & 0xFE) | bits
        out[..., 3] = col.reshape(out.shape[1], out.shape[0]).T
    else:
        t = out[..., :3].transpose(1, 0, 2).reshape(-1).copy()
        if len(bits) > len(t):
            raise ValueError("image too small")
        t[: len(bits)] = (t[: len(bits)] & 0xFE) | bits
        out[..., :3] = t.reshape(out.shape[1], out.shape[0], 3).transpose(1, 0, 2)
    return out
