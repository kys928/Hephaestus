# syntax=docker/dockerfile:1
# Exact runtime previously qualified on physical A100s and CPU. The build
# context is constructed by anvil_ctde_image_build.py, not the repository root.
FROM runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851 AS assemble
WORKDIR /build
COPY source.tar.gz overlay.tar.gz runtime.json extract.py /build/
RUN python - <<'PY'
import json
from hashlib import sha256
from pathlib import Path
from extract import extract_source, extract_overlay
root=Path("/opt/anvil-runtime")
root.mkdir()
raw=Path("runtime.json").read_bytes()
manifest=json.loads(raw)
source=Path("source.tar.gz").read_bytes()
overlay=Path("overlay.tar.gz").read_bytes()
assert sha256(source).hexdigest()==manifest["source_sha256"]
assert sha256(overlay).hexdigest()==manifest["overlay_sha256"]
extract_source(source,root/"source",manifest["source_sha256"])
assert sha256((root/"source"/"requirements-anvil-live.lock").read_bytes()).hexdigest()==manifest["lock_sha256"]
extract_overlay(overlay,root/"overlay")
(root/"runtime.json").write_bytes(raw)
PY
RUN chmod -R a-w /opt/anvil-runtime
# Preserve the exact qualified base and add only one reusable runtime layer.
FROM runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851
COPY --from=assemble /opt/anvil-runtime /opt/anvil-runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LABEL org.opencontainers.image.source="https://github.com/kys928/Hephaestus" \
      org.opencontainers.image.description="Anvil pinned offline CTDE training runtime"
# Manual operator image; base RunPod SSH/Jupyter startup, not gateway.
ENV PYTHONPATH=/opt/anvil-runtime/source/src:/opt/anvil-runtime/source/scripts:/opt/anvil-runtime/overlay
RUN test -x /opt/nvidia/nvidia_entrypoint.sh && test -x /start.sh \
 && printf '#!/bin/sh\nset -eu\nexport PYTHONPATH=/opt/anvil-runtime/source/src:/opt/anvil-runtime/source/scripts:/opt/anvil-runtime/overlay\nexport HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1\nexec python -u /opt/anvil-runtime/source/scripts/anvil_ctde_manual_train.py "$@"\n' > /usr/local/bin/anvil-train \
 && chmod 0555 /usr/local/bin/anvil-train
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh"]
CMD ["/start.sh"]
