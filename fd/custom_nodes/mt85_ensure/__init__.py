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


def ensure_checkpoint(ckpt_name, version_id, dl_url=""):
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
    if not vid and not dl_url:
        raise RuntimeError("mt85_ensure: no Civitai version id for %s" % ckpt_name)
    if dl_url:
        # fd-v6: per-job signed download URL (issued on the runner side
        # with the Civitai credential; the key itself never reaches the
        # worker). Required for login-gated (download-auth) models,
        # whose plain URL returns a login page instead of the file.
        url = dl_url
        print("[mt85_ensure] downloading %s via signed url" % ckpt_name,
              flush=True)
    else:
        url = "https://civitai.com/api/download/models/%d" % vid
        print("[mt85_ensure] downloading %s (version %d)" % (url, vid),
              flush=True)
    tmp = target + ".part"
    if os.path.exists(tmp):
        os.remove(tmp)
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
        }, "optional": {
            "dl_url": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("ckpt_name",)
    FUNCTION = "ensure"
    CATEGORY = "mt85"

    def ensure(self, ckpt_name, version_id, dl_url=""):
        ensure_checkpoint(ckpt_name, version_id, dl_url)
        return (ckpt_name,)


class MT85LoadCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "ckpt_name": ("STRING", {"default": ""}),
            "version_id": ("INT", {"default": 0, "min": 0, "max": 99999999}),
        }, "optional": {
            "dl_url": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load"
    CATEGORY = "mt85"

    def load(self, ckpt_name, version_id, dl_url=""):
        path = ensure_checkpoint(ckpt_name, version_id, dl_url)
        out = comfy.sd.load_checkpoint_guess_config(
            path, output_vae=True, output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings"))
        return out[:3]


VOL = "/runpod-volume"
# Top-level entries the maintenance node must never delete or move.
PROTECTED_TOP = {"runpod-slim", "models", "outputs"}


def _fail(msg):
    raise RuntimeError("MT85MAINT " + msg[:3200])


def _dir_stats(path):
    total = 0
    count = 0
    by_ext = {}
    for root, _dirs, files in os.walk(path):
        for fn in files:
            p = os.path.join(root, fn)
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            total += sz
            count += 1
            ext = os.path.splitext(fn)[1].lower() or "(none)"
            e = by_ext.setdefault(ext, [0, 0])
            e[0] += 1
            e[1] += sz
    return total, count, by_ext


def _survey(target):
    import hashlib
    path = os.path.join(VOL, target)
    if not os.path.isdir(path):
        _fail("survey: not a dir: %s" % path)
    total, count, by_ext = _dir_stats(path)
    parts = ["survey %s total=%d files=%d" % (target, total, count)]
    parts.append("ext: " + ", ".join(
        "%s=%dx%d" % (k, v[0], v[1]) for k, v in sorted(by_ext.items())))
    weights = []
    for root, _dirs, files in os.walk(path):
        for fn in sorted(files):
            if fn.endswith(".safetensors"):
                p = os.path.join(root, fn)
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    while True:
                        chunk = f.read(1 << 22)
                        if not chunk:
                            break
                        h.update(chunk)
                weights.append("%s %d %s" % (
                    os.path.relpath(p, path), os.path.getsize(p),
                    h.hexdigest()))
    parts.append("safetensors=%d" % len(weights))
    parts.extend(weights)
    _fail(" | ".join(parts))


def _diskfree():
    import shutil
    u = shutil.disk_usage(VOL)
    parts = ["diskfree total=%d free=%d used=%d" % (u.total, u.free, u.used)]
    for name in sorted(os.listdir(VOL)):
        p = os.path.join(VOL, name)
        if os.path.isdir(p):
            t, c, _e = _dir_stats(p)
            parts.append("%s=%d(%d files)" % (name, t, c))
        else:
            parts.append("%s=%d(file)" % (name, os.path.getsize(p)))
    _fail(" | ".join(parts))


def _check_rel(rel):
    rel = rel.strip("/")
    if not rel or rel.startswith("..") or "/../" in rel:
        _fail("bad path: %r" % rel)
    top = rel.split("/")[0]
    if top in PROTECTED_TOP:
        _fail("protected top-level: %s" % top)
    return rel


def _delete(rel, confirm):
    if confirm != "DELETE":
        _fail("delete requires confirm=DELETE")
    rel = _check_rel(rel)
    path = os.path.join(VOL, rel)
    if not os.path.exists(path):
        _fail("delete: missing: %s" % rel)
    import shutil
    if os.path.isdir(path):
        t, c, _e = _dir_stats(path)
        shutil.rmtree(path)
    else:
        t = os.path.getsize(path)
        c = 1
        os.remove(path)
    u = shutil.disk_usage(VOL)
    _fail("deleted %s bytes=%d files=%d free_after=%d" % (rel, t, c, u.free))


def _move(rel_src, rel_dst, confirm):
    if confirm != "MOVE":
        _fail("move requires confirm=MOVE")
    src = _check_rel(rel_src)
    dst = rel_dst.strip("/")
    if not dst or dst.startswith(".."):
        _fail("bad dst: %r" % rel_dst)
    import shutil
    sp = os.path.join(VOL, src)
    dp = os.path.join(VOL, dst)
    if not os.path.exists(sp):
        _fail("move: missing src: %s" % src)
    os.makedirs(os.path.dirname(dp), exist_ok=True)
    shutil.move(sp, dp)
    u = shutil.disk_usage(VOL)
    _fail("moved %s -> %s free=%d" % (src, dst, u.free))


class MT85VolumeMaint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "action": ("STRING", {"default": "diskfree"}),
            "target": ("STRING", {"default": ""}),
            "extra": ("STRING", {"default": ""}),
            "confirm": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "run"
    CATEGORY = "mt85"
    OUTPUT_NODE = True

    def run(self, action, target, extra, confirm):
        if action == "survey":
            _survey(target)
        elif action == "diskfree":
            _diskfree()
        elif action == "delete":
            _delete(target, confirm)
        elif action == "move":
            _move(target, extra, confirm)
        else:
            _fail("unknown action: %s" % action)
        return ()


NODE_CLASS_MAPPINGS = {
    "MT85EnsureCheckpoint": MT85EnsureCheckpoint,
    "MT85LoadCheckpoint": MT85LoadCheckpoint,
    "MT85VolumeMaint": MT85VolumeMaint,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MT85EnsureCheckpoint": "MT85 Ensure Checkpoint (Civitai)",
    "MT85LoadCheckpoint": "MT85 Load Checkpoint (Civitai)",
    "MT85VolumeMaint": "MT85 Volume Maintenance",
}
