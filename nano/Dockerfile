ARG BASE_IMAGE=vllm/vllm-openai:nightly-9192bb291ca9f67c264152a46458a9dbf97daf48
FROM ${BASE_IMAGE}
WORKDIR /opt/kaillm-nano
COPY kaillm_nano ./kaillm_nano
COPY tests ./tests
RUN python -c "import gguf; assert hasattr(gguf.GGMLQuantizationType, 'MXFP4')" || python -m pip install --no-cache-dir --upgrade gguf
RUN python -m unittest discover -s tests -v && python -m compileall -q kaillm_nano && \
    printf '%s\n' '#!/bin/sh' 'cd /opt/kaillm-nano || exit 1' 'exec python -m kaillm_nano.cli "$@"' > /opt/kaillm-nano/kaillm && chmod +x /opt/kaillm-nano/kaillm
ENV PATH="/opt/kaillm-nano:${PATH}"
ENTRYPOINT ["python", "-m", "kaillm_nano.probe"]
CMD ["attention"]
