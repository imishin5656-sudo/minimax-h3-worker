# modeltest85 worker fd-v5: ComfyUI + FaceDetailer (Impact-Pack) for
# RunPod Serverless, plus the MT85VolumeMaint node (volume survey /
# delete / move inside the serverless worker; no Pod involved).
# Base: official RunPod ComfyUI worker (same base as minimax-h3-worker).
# Adds:
#  - ComfyUI-Impact-Pack (FaceDetailer) + ComfyUI-Impact-Subpack
#    (UltralyticsDetectorProvider), pinned commits
#  - face_yolov8m.pt detector baked into the image (ultralytics/bbox)
#  - mt85_ensure custom nodes: checkpoint download from Civitai into
#    the network-volume checkpoints dir at job time (rotation), and
#    volume maintenance actions.
# Models live on the network volume (checkpoints etc. symlinked).
FROM runpod/worker-comfyui:5.10.0-base

WORKDIR /comfyui/custom_nodes

RUN git clone https://github.com/ltdrdata/ComfyUI-Impact-Pack.git ComfyUI-Impact-Pack && \
    cd ComfyUI-Impact-Pack && git checkout 7185cc86a2552fbc2b50f5d1161c8396055474e6
RUN git clone https://github.com/ltdrdata/ComfyUI-Impact-Subpack.git ComfyUI-Impact-Subpack && \
    cd ComfyUI-Impact-Subpack && git checkout b4bf952cde06df01eb3deff27d6dc6a9fc9d464a
RUN for f in /comfyui/custom_nodes/*/requirements.txt; do \
    if [ -f "$f" ]; then python3 -m pip install --no-cache-dir -r "$f" || exit 1; fi; \
    done
RUN python3 -m pip install --no-cache-dir ultralytics segment-anything scikit-image piexif

COPY custom_nodes/mt85_ensure /comfyui/custom_nodes/mt85_ensure

# Face detector model baked in (matches the Mac production FACE_MODEL).
RUN mkdir -p /comfyui/models/ultralytics/bbox && \
    python3 -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt', '/comfyui/models/ultralytics/bbox/face_yolov8m.pt')" && \
    ls -la /comfyui/models/ultralytics/bbox/

# --- model folders: point ComfyUI's model dirs at the network volume ---
# (ultralytics and sams stay inside the image on purpose.)
RUN for t in checkpoints loras vae vae_approx clip clip_vision text_encoders diffusion_models unet controlnet embeddings upscale_models configs; do \
      rm -rf "/comfyui/models/$t"; \
      ln -s "/runpod-volume/models/$t" "/comfyui/models/$t"; \
    done

WORKDIR /comfyui
# Handler/CMD are inherited from the base worker image (stock handler,
# returns images as base64, same contract as w2-comfyui-sdxl).
