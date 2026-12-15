# Application image: payload only. No compiler, no apt, no pip, no git, no RUN.
#
# Everything this image contains was produced by `buildctl compile` in the pinned builder and
# verified by `buildctl verify`. COPY is the whole build: with an unchanged payload the same
# image ID comes back, and a changed script costs one small layer.
ARG RUNTIME_BASE=localhost/oicm/ds41h:runtime-base-r12.1
FROM ${RUNTIME_BASE}

# Three groups, three layers: an /app edit must not rewrite the 300 MB source+artifact layer, and
# a kernel edit must not rewrite /app.
COPY rootfs/app/    /app/
COPY rootfs/srv/ds41h/ds41h/  /srv/ds41h/ds41h/
COPY rootfs/srv/ds41h/build/  /srv/ds41h/build/

# Provenance travels with the image: the exact payload manifest and its digest.
COPY payload-manifest.json /srv/ds41h/PAYLOAD_MANIFEST.json

LABEL ai.ds41h.role="app" \
      ai.ds41h.assembly="payload-copy" \
      ai.ds41h.payload-manifest="/srv/ds41h/PAYLOAD_MANIFEST.json"
