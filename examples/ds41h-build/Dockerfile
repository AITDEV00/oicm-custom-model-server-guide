FROM scratch AS oicm-verification
COPY files/model-stub /model

ARG DS41H_BASE_IMAGE
FROM ${DS41H_BASE_IMAGE}
USER root
COPY --chown=10000:10000 app/ /app/
COPY --chown=10000:10000 --chmod=0644 build/native.env /srv/ds41h/ds41h/deploy/h200/native.env
COPY --chown=10000:10000 --chmod=0644 build/config.env /srv/ds41h/ds41h/fpr/config/h200_r11_dynk.env
COPY --chown=10000:10000 files/tests/moe_decide.cpp files/tests/moe_decide.h /srv/ds41h/ds41h/fpr/core/src/p0/
COPY files/ /opt/ds41h-build/
RUN rm -f /opt/ds41h-build/model-stub/config.json \
    && bash -n /app/startup.sh /app/runtime.sh /opt/ds41h-build/build-native.sh
USER root
RUN MAX_JOBS=8 bash /opt/ds41h-build/build-native.sh \
    && rm -f /tmp/moe_boundary_test
USER 10000:10000
RUN --mount=type=bind,from=oicm-verification,source=/model,target=/model,readonly \
    MODEL_DOWNLOAD_FOLDER=/model STARTUP_SKIP_CUDA_PROBE=1 STARTUP_STOP_AFTER=assert /app/startup.sh
RUN python3 -B /opt/ds41h-build/test-adapter.py

USER 10000:10000
WORKDIR /app
ENTRYPOINT ["/app/startup.sh"]
