FROM ubuntu:22.04

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /usr/local/bin/
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml uv.lock requirements.txt requirements_extra.txt requirements_harmony.txt requirements_leiden.txt requirements_tsne.txt pypi_README.rst LICENSE THIRD_PARTY_NOTICES.md .python-version ./
COPY scarf ./scarf
# .dockerignore keeps .git out of the image, so setuptools-scm cannot read the
# version. To record it, pass a PEP 440 version, for example
# --build-arg SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SCARF=0.34.0
ARG SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SCARF=0+unknown
RUN uv sync --locked --no-editable --extra extra --extra harmony --extra leiden --extra tsne --python 3.12 \
    && uv cache clean

ENV PATH="/workspace/.venv/bin:$PATH"
