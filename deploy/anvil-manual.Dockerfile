# Thin manual operator image; do not rebuild or modify qualified runtime.
FROM ghcr.io/kys928/hephaestus-anvil-runtime@sha256:ad1c0974e7079c925c8ccdd11987397b5c8dadf7ef64a62904acb0fd23a869f8
USER root
COPY docs/operations/anvil-ctde-judge-length-worker.py /opt/anvil-manual/worker.py
COPY deploy/anvil-v6-manual.sh /usr/local/bin/anvil-v6
RUN test -x /opt/nvidia/nvidia_entrypoint.sh && test -x /start.sh \
 && chmod 0555 /usr/local/bin/anvil-v6 \
 && chmod 0444 /opt/anvil-manual/worker.py \
 && chmod 0555 /opt/anvil-manual
ENV PYTHONPATH=/opt/anvil-runtime/source/src:/opt/anvil-runtime/source/scripts:/opt/anvil-runtime/overlay
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh"]
CMD ["/start.sh"]
