"""mt85_ensure: checkpoint placement inside the serverless worker.

Two nodes:
  - MT85EnsureCheckpoint: returns the checkpoint filename as STRING
    after ensuring the file exists (kept for completeness; note the
    stock CheckpointLoaderSimple rejects linked STRING for its combo
    input, so production workflows use the loader below).
  - MT85LoadCheckpoint: takes ckpt_name + Civitai version id as plain
    widget values, ensures the file, then loads it exactly like
    CheckpointLoaderSimple (MODEL / CLIP / VAE outputs).

"Ensuring" means:
  1. remove the other modeltest85 rotation checkpoints from the
     checkpoints dir (network volume) -- the resident production
     checkpoint (#5 Unholy Desire) and unrelated files are never
     touched;
  2. if the requested checkpoint is missing (or implausibly small),
     download it from Civitai directly into the checkpoints dir
     (atomic .part -> rename, size sanity check).

This keeps model placement 100% inside serverless: no Pod, no
external transfer step.
"""
import os
import urllib.request

import comfy.sd
import folder_paths

# filename -> (civitai version id, minimum plausible size in bytes)
ROTATION = {
    "WAI-Nsfw-Illustrious-17.safetensors": (2883731, 6_000_000_000),
    "UnholyDesireMixSinisterAesthetic_V9_Illustrious.safetensors": (3313575, 6_000_000_000),
    "rinFlanimeIllustrious_v40.safetensors": (2944197, 6_000_000_000),
    "rinIllusionRNSFW_v30.safetensors": (2771314, 6_000_000_000),
    "HakutoXL_V2.safetensors": (2870011, 6_000_000_000),
    "ilustmix_v111.safetensors": (2807896, 6_000_000_000),
    "Illustrijv21.safetensors": (2728617, 6_000_000_000),
    "FiaMix_Illustrious-XL-v3.27_oj.safetensors": (3476405, 6_000_000_000),
    "Oilecule30.safetensors": (3464746, 6_000_000_000),
    "dreamisoaRemixAnime_illV2.safetensors": (3443558, 6_000_000_000),
    "ItNsIllustriousMergeV4_special.safetensors": (2559810, 6_000_000_000),
    "DarkBubble_HyperB_v5d.safetensors": (3474277, 6_000_000_000),
    "SemiRealMMv5.safetensors": (3441825, 6_000_000_000),
    "arBlend_v50f.fp16.safetensors": (3322019, 6_000_000_000),
    "animeArtFlow_v60f_bakedVAE.fp16.safetensors": (3365667, 6_000_000_000),
    "animePopCute_v60f.fp16.safetensors": (3292855, 6_000_000_000),
    "TPG_SemiReal_4.safetensors": (3467102, 6_000_000_000),
}
# Never deleted by the rotation cleanup (production base for work No.2,
# resident on the volume before this test existed).
KEEP = {"UnholyDesireMixSinisterAesthetic_V9_Illustrious.safetensors"}


def _census(base):
    """Compact volume census for failure diagnostics (the exception
    message is the only channel back from a serverless worker)."""
    import shutil
    parts = []
    try:
        u = shutil.disk_usage(base)
        parts.append("disk_usage(%s) total=%d free=%d" % (base, u.total, u.free))
    except Exception as e:
        parts.append("disk_usage err %s" % e)
    vol = "/runpod-volume"
    try:
        for name in sorted(os.listdir(vol)):
            p = os.path.join(vol, name)
            total = 0
            if os.path.isdir(p):
                for root, _dirs, files in os.walk(p):
                    for fn in files:
                        try:
                            total += os.path.getsize(os.path.join(root, fn))
                        except OSError:
                            pass
            else:
                total = os.path.getsize(p)
            parts.append("%s=%d" % (name, total))
    except Exception as e:
        parts.append("vol list err %s" % e)
    try:
        items = []
        for fn in sorted(os.listdir(base)):
            try:
                items.append("%s:%d" % (fn, os.path.getsize(os.path.join(base, fn))))
            except OSError:
                items.append(fn + ":?")
        parts.append("checkpoints[" + ", ".join(items) + "]")
    except Exception as e:
        parts.append("ckpt list err %s" % e)
    return " | ".join(parts)[:3500]


def ensure_checkpoint(ckpt_name, version_id):
    dirs = folder_paths.get_folder_paths("checkpoints")
    base = dirs[0]
    target = os.path.join(base, ckpt_name)
    # rotation cleanup: drop the other test checkpoints first so the
    # volume (only ~12GB free) never holds two of them at once
    for fn in ROTATION:
        if fn != ckpt_name and fn not in KEEP:
            p = os.path.join(base, fn)
            if os.path.exists(p):
                os.remove(p)
    min_size = ROTATION.get(ckpt_name, (version_id, 1_000_000_000))[1]
    if os.path.exists(target) and os.path.getsize(target) >= min_size:
        print("[mt85_ensure] present: %s" % ckpt_name, flush=True)
        return target
    import shutil
    usage = shutil.disk_usage(base)
    print("[mt85_ensure] disk at %s: total=%d free=%d need=%d"
          % (base, usage.total, usage.free, min_size), flush=True)
    if usage.free < min_size + 500_000_000:
        raise RuntimeError(
            "mt85_ensure: insufficient volume space at %s: free=%d bytes, "
            "need=%d bytes for %s" % (base, usage.free, min_size, ckpt_name))
    vid = version_id or ROTATION.get(ckpt_name, (0, 0))[0]
    if not vid:
        raise RuntimeError("mt85_ensure: no Civitai version id for %s" % ckpt_name)
    url = "https://civitai.com/api/download/models/%d" % vid
    tmp = target + ".part"
    if os.path.exists(tmp):
        os.remove(tmp)
    print("[mt85_ensure] downloading %s (version %d)" % (url, vid), flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except OSError as e:
        raise RuntimeError("mt85_ensure download failed: %s | census: %s"
                           % (e, _census(base)))
    size = os.path.getsize(tmp)
    print("[mt85_ensure] downloaded %d bytes -> %s" % (size, ckpt_name), flush=True)
    if size < min_size:
        os.remove(tmp)
        raise RuntimeError(
            "mt85_ensure: download too small (%d bytes) for %s" % (size, ckpt_name))
    os.rename(tmp, target)
    return target


class MT85EnsureCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "ckpt_name": ("STRING", {"default": ""}),
            "version_id": ("INT", {"default": 0, "min": 0, "max": 99999999}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("ckpt_name",)
    FUNCTION = "ensure"
    CATEGORY = "mt85"

    def ensure(self, ckpt_name, version_id):
        ensure_checkpoint(ckpt_name, version_id)
        return (ckpt_name,)


class MT85LoadCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "ckpt_name": ("STRING", {"default": ""}),
            "version_id": ("INT", {"default": 0, "min": 0, "max": 99999999}),
        }}

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load"
    CATEGORY = "mt85"

    def load(self, ckpt_name, version_id):
        path = ensure_checkpoint(ckpt_name, version_id)
        out = comfy.sd.load_checkpoint_guess_config(
            path, output_vae=True, output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings"))
        return out[:3]


NODE_CLASS_MAPPINGS = {
    "MT85EnsureCheckpoint": MT85EnsureCheckpoint,
    "MT85LoadCheckpoint": MT85LoadCheckpoint,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MT85EnsureCheckpoint": "MT85 Ensure Checkpoint (Civitai)",
    "MT85LoadCheckpoint": "MT85 Load Checkpoint (Civitai)",
}
