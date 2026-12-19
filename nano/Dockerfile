# Use a CUDA vLLM base with ca8a384c and its matching Torch/Triton packages.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /opt/kaillm-nano
COPY kaillm_nano ./kaillm_nano
COPY tests ./tests
RUN python -m unittest discover -s tests -v
ENTRYPOINT ["python", "-m", "kaillm_nano.probe"]
CMD ["attention"]
