"""
Krea Multi Lora — regional multi-LoRA for Krea 2 in Forge Neo.

Port of "Krea2RegionalMultiLoRA (By Fedor)" from
https://github.com/CliffNodes/Krea2-Multi-Character-Lora-Node-w-bounding-box
to Forge Neo.

Each region's LoRA activation delta (x @ down.T @ up.T * scale) is added AT
FORWARD TIME, multiplied by a per-region token mask. Outside its box the mask
is 0, so the LoRA physically cannot act there — a hard spatial guarantee, not
an attention-bias nudge.

Features:
  * 2 regions with Left/Right, Top/Bottom or custom boxes.
  * LoRA A/B matrices are loaded raw (kohya / diffusers / LoKr) and matched to
    live model Linears by normalized name. Works on fp8/int8/GGUF checkpoints:
    quantized weights are never touched.
  * Token masks are built at runtime from the real latent grid (patch size 2),
    with inward feathering so a LoRA delta cannot leak into a neighbour's box.
  * Integration: a model_function_wrapper installs forward hooks only for the
    duration of apply_model. No monkey-patching, no conflicts with other
    extensions (e.g. krea2-identity-edit).

Caveats:
  * Text (prompt) tokens are NOT masked; only image tokens are.
  * Only Krea 2 (SingleStreamDiT) is supported; other models pass through.
"""

import logging
import os
import re
import weakref

import gradio as gr
import safetensors.torch
import torch

import modules.scripts as scripts
from modules import shared

TAG = "[KreaMultiLora]"
_COMPUTE_DTYPE = torch.bfloat16

try:
    import networks
    _NETWORKS_AVAILABLE = True
except ImportError:
    networks = None
    _NETWORKS_AVAILABLE = False


# --------------------------------------------------------------------------
# LoRA loading + layer matching
# --------------------------------------------------------------------------

def _norm_key(s):
    s = s.lower()
    for pre in ("lora_unet_", "lora_te_", "lora_", "diffusion_model.",
                "diffusion_model_", "transformer.", "transformer_",
                "model.diffusion_model.", "model.", "base_model."):
        if s.startswith(pre):
            s = s[len(pre):]
            break
    s = s.replace(".", "").replace("_", "")
    if s.startswith("transformer"):
        s = s[len("transformer"):]
    return s


def _load_lora_matrices(path):
    """{ module_sig: entry } in fp32 on CPU.
    LoRA entry: {'kind':'lora', 'down':T, 'up':T, 'scale':float}
      - kohya (lora_down/up + alpha) and diffusers (lora_A/B).
    LoKr entry: {'kind':'lokr', 'w1':T, 'w2':T, 'scale':float}
      - Kronecker factors (ai-toolkit / LyCORIS), direct or a@b decomposed."""
    sd = safetensors.torch.load_file(path)
    groups = {}
    lokr_groups = {}
    alphas = {}
    for k, v in sd.items():
        if k.endswith(".alpha") or k.endswith("alpha"):
            base = re.sub(r"\.?alpha$", "", k)
            alphas[base] = float(v.flatten()[0].item())
            continue
        m = re.search(r"(.*?)\.(lora_down|lora_A)\.weight$", k)
        if m:
            groups.setdefault(m.group(1), {})["down"] = v.float()
            continue
        m = re.search(r"(.*?)\.(lora_up|lora_B)\.weight$", k)
        if m:
            groups.setdefault(m.group(1), {})["up"] = v.float()
            continue
        m = re.search(r"(.*?)\.(lokr_w1_a|lokr_w1_b|lokr_w2_a|lokr_w2_b|lokr_w1|lokr_w2|lokr_t2)(\.weight)?$", k)
        if m:
            lokr_groups.setdefault(m.group(1), {})[m.group(2)] = v.float()
            continue

    out = {}
    for base, mats in groups.items():
        if "down" not in mats or "up" not in mats:
            continue
        down, up = mats["down"], mats["up"]
        rank = down.shape[0]
        alpha = alphas.get(base, alphas.get(base + ".alpha", float(rank)))
        out[_norm_key(base)] = {
            "kind": "lora",
            "down": down,
            "up": up,
            "scale": float(alpha) / float(rank),
        }

    for base, mats in lokr_groups.items():
        if "lokr_t2" in mats:
            logging.warning(f"{TAG} '{base}' uses tucker LoKr (conv); skipping.")
            continue
        dim = None
        if "lokr_w1" in mats:
            w1 = mats["lokr_w1"]
        elif "lokr_w1_a" in mats and "lokr_w1_b" in mats:
            w1 = mats["lokr_w1_a"] @ mats["lokr_w1_b"]
            dim = mats["lokr_w1_b"].shape[0]
        else:
            continue
        if "lokr_w2" in mats:
            w2 = mats["lokr_w2"]
        elif "lokr_w2_a" in mats and "lokr_w2_b" in mats:
            w2 = mats["lokr_w2_a"] @ mats["lokr_w2_b"]
            dim = mats["lokr_w2_b"].shape[0]
        else:
            continue
        if w1.dim() != 2 or w2.dim() != 2:
            continue
        alpha = alphas.get(base, None)
        scale = (alpha / dim) if (alpha is not None and dim is not None) else 1.0
        out[_norm_key(base)] = {
            "kind": "lokr",
            "w1": w1,
            "w2": w2,
            "scale": float(scale),
        }
    return out


def _resolve_lora_path(lora_name):
    if not lora_name or lora_name == "None":
        return None
    if _NETWORKS_AVAILABLE and hasattr(networks, "available_network_aliases"):
        aliases = networks.available_network_aliases
        entry = aliases.get(lora_name) or aliases.get(lora_name.lower())
        if entry is not None and getattr(entry, "filename", None):
            return entry.filename
    for root in (getattr(shared.cmd_opts, "lora_dir", None),
                 getattr(shared.cmd_opts, "ui_lora_dir", None),
                 getattr(shared.cmd_opts, "extra_networks_dir", None)):
        if not root:
            continue
        cand = os.path.join(root, lora_name)
        if os.path.isfile(cand):
            return cand
        cand = os.path.join(root, lora_name + ".safetensors")
        if os.path.isfile(cand):
            return cand
    if os.path.isfile(lora_name):
        return lora_name
    return None


def _lora_choices():
    if _NETWORKS_AVAILABLE and hasattr(networks, "available_network_aliases"):
        return ["None"] + sorted(x.name for x in networks.available_network_aliases.values())
    return ["None"]


def _iter_named_linears(module):
    for name, sub in module.named_modules():
        if isinstance(sub, torch.nn.Linear) or hasattr(sub, "weight"):
            yield name, sub


# --------------------------------------------------------------------------
# token-grid masks
# --------------------------------------------------------------------------

def _rect_token_mask_inward(rows, cols, nx0, ny0, nx1, ny1, feather):
    """Feather ramps INWARD only: exactly 0 at/outside the box edge, rising to
    1 inside it. Prevents a region's LoRA delta from leaking into a
    neighbour's box. Ramp capped at half the box so small boxes still reach
    full strength at their centre."""
    c0, c1 = nx0 * cols, nx1 * cols
    r0, r1 = ny0 * rows, ny1 * rows
    fc = max(1e-3, min(feather * cols, max(1e-3, 0.5 * (c1 - c0))))
    fr = max(1e-3, min(feather * rows, max(1e-3, 0.5 * (r1 - r0))))
    cc = torch.arange(cols, dtype=torch.float32).unsqueeze(0)
    rr = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
    tx = (torch.minimum(cc - c0, c1 - cc) / fc).clamp(0.0, 1.0)
    ty = (torch.minimum(rr - r0, r1 - rr) / fr).clamp(0.0, 1.0)
    in_x = tx * tx * (3.0 - 2.0 * tx)
    in_y = ty * ty * (3.0 - 2.0 * ty)
    return (in_y * in_x).reshape(-1).clamp(0.0, 1.0)


# --------------------------------------------------------------------------
# forward-time injection session
# --------------------------------------------------------------------------

def _lokr_delta(xf, w1_d, w2_d):
    """kron(w1, w2) @ x without materializing the full weight."""
    uq = w1_d.shape[1]
    hg = xf.reshape(*xf.shape[:-1], uq, -1)
    hb = torch.nn.functional.linear(hg, w2_d)
    hc = torch.nn.functional.linear(hb.transpose(-1, -2), w1_d)
    return hc.transpose(-1, -2).reshape(*xf.shape[:-1], -1)


def _make_hook(session, entries):
    """entries = [(region_idx, prepared_entry), ...] for ONE Linear.
    LoRA:  out += mask_i * (x @ down_i.T @ up_i.T)   (scale folded into up_d)
    LoKr:  out += mask_i * (kron(w1_i, w2_i) @ x)    (scale folded into w1_d)"""
    def hook(module, inp, out):
        if not torch.is_tensor(out) or out.dim() < 2:
            return out
        x = inp[0]
        if not torch.is_tensor(x) or x.dim() < 2:
            return out
        seq = x.shape[-2]
        xf = x.to(_COMPUTE_DTYPE)
        res = None
        for ridx, d in entries:
            if d["kind"] == "lokr":
                delta = _lokr_delta(xf, d["w1_d"], d["w2_d"])
            else:
                delta = (xf @ d["down_d"].t()) @ d["up_d"].t()
            masked = session._full_mask(ridx, seq, out.dim()) * delta
            res = masked if res is None else res + masked
        if res is None:
            return out
        return out + res.to(out.dtype)
    return hook


class _RegionalSession:
    """Builds token masks at runtime from the real latent grid and installs
    forward hooks on every Linear any region's LoRA targets."""

    def __init__(self, patcher, region_loras, norm_boxes, seam_feather,
                 blend_override, canvas_w, canvas_h):
        # Weakref: the session lives inside the patcher's model options; a
        # strong back-reference would pin the UNet (ComfyUI logs "Potential
        # memory leak with model Krea2"). The patcher is only needed while
        # sampling runs, when it is alive.
        self._patcher_ref = (
            weakref.ref(patcher) if patcher is not None else (lambda: None)
        )
        self.region_loras = region_loras      # [{sig: {down,up,scale}}] per region
        self.norm_boxes = norm_boxes          # [(x0,y0,x1,y1)] per region
        self.seam_feather = seam_feather
        self.blend_override = blend_override
        self.canvas_w, self.canvas_h = canvas_w, canvas_h
        self.n_img = 0
        self._txtlen = None
        self._layer_map = None
        self._prepared = False
        self._full_mask_cache = {}
        self._masks_d = []

    def _diffusion_model(self):
        patcher = self._patcher_ref()
        if patcher is None:
            raise RuntimeError(f"{TAG} session outlived its model patcher")
        m = patcher.model
        return getattr(m, "diffusion_model", m)

    def _build_layer_map(self, dm):
        layer_map = {}
        matched_per_region = [0] * len(self.region_loras)
        for name, mod in _iter_named_linears(dm):
            sig = _norm_key(name)
            entries = []
            for ridx, lora in enumerate(self.region_loras):
                d = lora.get(sig)
                if d is not None:
                    entries.append((ridx, d))
                    matched_per_region[ridx] += 1
            if entries:
                layer_map[name] = (weakref.ref(mod), entries)
        for ridx, count in enumerate(matched_per_region):
            targets = len(self.region_loras[ridx])
            logging.info(f"{TAG} region {ridx}: matched {count}/{targets} LoRA layers.")
            if count == 0 and targets > 0:
                logging.warning(f"{TAG} region {ridx} matched 0 layers — "
                                f"LoRA key format may not map onto this model.")
        return layer_map

    def _resolve_grid(self, x):
        """Token grid from the runtime latent [B,C,H,W]; Krea2 patch size = 2."""
        if torch.is_tensor(x) and x.dim() >= 4:
            H, W = int(x.shape[-2]), int(x.shape[-1])
            rows, cols = H // 2, W // 2
            if rows > 0 and cols > 0:
                return rows, cols, "latent"
        rows = max(1, self.canvas_h // 16)
        cols = max(1, self.canvas_w // 16)
        return rows, cols, "canvas-fallback"

    def _build_masks_now(self, rows, cols):
        n_regions = len(self.norm_boxes)
        masks = []
        for (x0, y0, x1, y1) in self.norm_boxes:
            masks.append(_rect_token_mask_inward(rows, cols, x0, y0, x1, y1,
                                                 self.seam_feather))
        blend = float(max(0.0, min(1.0, self.blend_override)))
        if blend > 0.0 and n_regions > 0:
            uniform = 1.0 / n_regions
            masks = [(1.0 - blend) * m + blend * uniform for m in masks]
        return masks

    def _prepare(self, dev, x):
        cdt = _COMPUTE_DTYPE
        self._dev = dev
        for name, (_mod_ref, entries) in self._layer_map.items():
            for ridx, d in entries:
                if "down_d" in d or "w1_d" in d:
                    continue
                if d["kind"] == "lokr":
                    d["w1_d"] = d["w1"].to(dev, cdt) * d["scale"]
                    d["w2_d"] = d["w2"].to(dev, cdt)
                else:
                    d["down_d"] = d["down"].to(dev, cdt)
                    d["up_d"] = d["up"].to(dev, cdt) * d["scale"]
        rows, cols, src = self._resolve_grid(x)
        self.n_img = rows * cols
        masks = self._build_masks_now(rows, cols)
        self._masks_d = [m.to(dev, cdt) for m in masks]
        self._full_mask_cache = {}
        self._grid_info = (rows, cols, src)
        self._prepared = True

    def _full_mask(self, ridx, seq, ndim):
        """Full-sequence mask: zeros over the text prefix, region mask over the
        image-token block. Krea2's combined sequence is [text | image]; we
        place the mask at [txtlen : txtlen + n_img] when the text length is
        known, and fall back to the trailing block otherwise."""
        key = (ridx, seq, ndim, self._txtlen)
        fm = self._full_mask_cache.get(key)
        if fm is None:
            mv = self._masks_d[ridx]
            base = torch.zeros(seq, device=self._dev, dtype=_COMPUTE_DTYPE)
            n_img = self.n_img
            if n_img <= 0 or n_img > seq:
                base[:] = mv.mean()
            else:
                start = seq - n_img  # trailing block (correct when unpadded)
                if self._txtlen is not None and 0 <= self._txtlen <= seq - n_img:
                    start = self._txtlen  # exact image span, padding-safe
                base[start:start + n_img] = mv
            fm = base.view(*([1] * (ndim - 2)), seq, 1)
            self._full_mask_cache[key] = fm
        return fm

    def _extract_txtlen(self, c):
        """Text-token count from the conditioning dict passed to the wrapper.
        Krea2's c_crossattn is (B, 1, txt_seq, fused); txt_seq = shape[-2]."""
        ctx = c.get("c_crossattn", None) if isinstance(c, dict) else None
        if torch.is_tensor(ctx) and ctx.dim() >= 2:
            return int(ctx.shape[-2])
        return None

    def run(self, apply_model, x, t, c):
        dm = self._diffusion_model()
        if dm.__class__.__name__ != "SingleStreamDiT":
            return apply_model(x, t, **c)
        if self._layer_map is None:
            self._layer_map = self._build_layer_map(dm)
        self._txtlen = self._extract_txtlen(c)
        if not self._prepared:
            dev = x.device if torch.is_tensor(x) else getattr(self, "_dev", torch.device("cpu"))
            self._prepare(dev, x)
            rows, cols, src = self._grid_info
            shp = tuple(x.shape) if torch.is_tensor(x) else None
            logging.info(f"{TAG} prepared on {dev} | latent={shp} grid={rows}x{cols} "
                         f"({src}) n_img={self.n_img} regions={len(self._masks_d)}")
        layers = self._live_layers(dm)
        handles = []
        try:
            for mod, entries in layers:
                handles.append(mod.register_forward_hook(_make_hook(self, entries)))
            return apply_model(x, t, **c)
        finally:
            for h in handles:
                h.remove()

    def _live_layers(self, dm):
        """Dereference the weak layer map; rebuild once if the model was
        replaced since this session was prepared."""
        layers = []
        for name, (mod_ref, entries) in self._layer_map.items():
            mod = mod_ref()
            if mod is None:
                self._layer_map = self._build_layer_map(dm)
                layers = []
                for _name, (ref, ents) in self._layer_map.items():
                    live = ref()
                    if live is None:
                        raise RuntimeError(f"{TAG} model modules vanished "
                                           f"during layer-map rebuild")
                    layers.append((live, ents))
                return layers
            layers.append((mod, entries))
        return layers


def _make_wrapper(session):
    def wrapper(apply_model, kwargs):
        x = kwargs.get("input")
        t = kwargs.get("timestep")
        c = kwargs.get("c")
        return session.run(apply_model, x, t, c)
    return wrapper


# --------------------------------------------------------------------------
# Forge Script
# --------------------------------------------------------------------------

_SPLIT_LEFT_RIGHT = "Left / Right"
_SPLIT_TOP_BOTTOM = "Top / Bottom"
_SPLIT_CUSTOM = "Custom"


class KreaMultiLoraScript(scripts.Script):
    def title(self):
        return "Krea Multi Lora"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Group():
            with gr.Accordion("Krea Multi Lora", open=False):
                enabled = gr.Checkbox(label="Enable Krea Multi Lora", value=False)
                split_mode = gr.Dropdown(
                    choices=[_SPLIT_LEFT_RIGHT, _SPLIT_TOP_BOTTOM, _SPLIT_CUSTOM],
                    value=_SPLIT_LEFT_RIGHT, label="Split mode")

                with gr.Row():
                    r1_lora = gr.Dropdown(choices=_lora_choices(), value="None", label="Region 1 LoRA")
                    r1_strength = gr.Slider(0.0, 2.0, value=1.2, step=0.05, label="Region 1 strength")
                with gr.Row():
                    r1_x0 = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Region 1 x0")
                    r1_y0 = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Region 1 y0")
                    r1_x1 = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Region 1 x1")
                    r1_y1 = gr.Slider(0.0, 1.0, value=1.0, step=0.01, label="Region 1 y1")

                with gr.Row():
                    r2_lora = gr.Dropdown(choices=_lora_choices(), value="None", label="Region 2 LoRA")
                    r2_strength = gr.Slider(0.0, 2.0, value=1.2, step=0.05, label="Region 2 strength")
                with gr.Row():
                    r2_x0 = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Region 2 x0")
                    r2_y0 = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Region 2 y0")
                    r2_x1 = gr.Slider(0.0, 1.0, value=1.0, step=0.01, label="Region 2 x1")
                    r2_y1 = gr.Slider(0.0, 1.0, value=1.0, step=0.01, label="Region 2 y1")

                feather = gr.Slider(0.0, 0.5, value=0.08, step=0.01, label="Seam feather")
                blend_override = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Blend override (0 = clean split)")

        return [enabled, split_mode, r1_lora, r1_strength, r1_x0, r1_y0, r1_x1, r1_y1,
                r2_lora, r2_strength, r2_x0, r2_y0, r2_x1, r2_y1, feather, blend_override]

    def process_batch(self, p, *args, **kwargs):
        if not args or not args[0]:
            return

        (enabled, split_mode, r1_lora, r1_strength, r1_x0, r1_y0, r1_x1, r1_y1,
         r2_lora, r2_strength, r2_x0, r2_y0, r2_x1, r2_y1, feather, blend_override) = args[:16]

        dm = getattr(p.sd_model.forge_objects.unet.model, "diffusion_model", None)
        if dm is None or dm.__class__.__name__ != "SingleStreamDiT":
            logging.warning(f"{TAG} only works with Krea 2 checkpoints; skipping.")
            return

        region_loras = []
        norm_boxes = []

        def add_region(lora_name, strength, bbox):
            if not lora_name or lora_name == "None" or strength <= 0:
                return
            path = _resolve_lora_path(lora_name)
            if not path:
                logging.warning(f"{TAG} LoRA '{lora_name}' not found, skipping region.")
                return
            weights = _load_lora_matrices(path)
            region_loras.append(weights)
            norm_boxes.append(bbox)

        if split_mode == _SPLIT_CUSTOM:
            add_region(r1_lora, r1_strength, (r1_x0, r1_y0, r1_x1, r1_y1))
            add_region(r2_lora, r2_strength, (r2_x0, r2_y0, r2_x1, r2_y1))
        elif split_mode == _SPLIT_TOP_BOTTOM:
            add_region(r1_lora, r1_strength, (0.0, 0.0, 1.0, 0.5))
            add_region(r2_lora, r2_strength, (0.0, 0.5, 1.0, 1.0))
        else:
            add_region(r1_lora, r1_strength, (0.0, 0.0, 0.5, 1.0))
            add_region(r2_lora, r2_strength, (0.5, 0.0, 1.0, 1.0))

        if not region_loras:
            return

        patcher = p.sd_model.forge_objects.unet
        session = _RegionalSession(patcher, region_loras, norm_boxes, feather,
                                   blend_override, p.width, p.height)
        patcher.set_model_unet_function_wrapper(_make_wrapper(session))
        logging.info(f"{TAG} active: {len(region_loras)} region(s)")
