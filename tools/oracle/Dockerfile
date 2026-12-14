# The oracle image: the CPU references (tools/oracle/run_in_container.sh), CPU torch and what the reference
# scripts import - no CUDA, no XPU, no vLLM.
#   docker build -f tools/oracle/Dockerfile -t b70-oracle:2 -t b70-oracle:latest tools/oracle
# Runs as any uid (run_in_container.sh passes -u uid:gid and HOME=/scratch): the venv is root-owned, world-readable.
FROM ubuntu:26.04
# g++ + python3-dev: stream.py's C++ dequant is built on first use by torch.utils.cpp_extension
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-dev g++ \
    && apt-get dist-clean
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY torch_requirements.txt /opt/torch_requirements.txt
RUN python3 -m venv /opt/venv \
    && pip install --index-url https://download.pytorch.org/whl/cpu -r /opt/torch_requirements.txt
COPY requirements.txt /opt/requirements.txt
RUN pip install -r /opt/requirements.txt && chmod -R a+rX /opt/venv
LABEL org.opencontainers.image.source="https://github.com/urakozz/intel-arc-inference-server"
LABEL org.opencontainers.image.description="CPU reference environment of the B70 engine (torch CPU, transformers)"
