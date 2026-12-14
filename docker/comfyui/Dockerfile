# ComfyUI + WanVideoWrapper 运行镜像（Blackwell 兼容：CUDA 13 + 新版 PyTorch）
ARG PYTORCH_IMAGE=pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
FROM ${PYTORCH_IMAGE}

# FROM 之前那个 ARG 只对"外部"可见，构建阶段里取不到值——必须在 stage 内重新声明一次，
# 否则 ${PIP_INDEX_URL} 展开成空串。这里直接转成 ENV：pip 原生读这两个变量，
# 下面所有 pip install（含三个插件的 requirements.txt）就都走国内源，
# 不用逐行加 -i 而漏掉一处就又去爬 pypi.org（实测 125~225kB/s，单个 wheel 要 10 分钟）。
#
# 必须带第二个国内源：清华源整仓没有 comfyui-workflow-templates-media-assets-02
# （包页直接 404），只配它一个会在 ComfyUI requirements 解析到最后一步时
# "No matching distribution found"。阿里云有，实测可下（42MB 约 40s）。
# 不要把官方 pypi.org 当回落源：这台机器到 files.pythonhosted.org 会静默卡死
# （实测 45 秒网卡 rx=0，不是慢而是不动），会把整个构建挂住。
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_EXTRA_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL} \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      git ffmpeg libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 build-essential \
    && rm -rf /var/lib/apt/lists/*

# GitHub 克隆带国内镜像兜底（ghfast.top）。pip 侧不需要再写 -i / 回落链：
# 两个国内索引已经由上面的 ENV 全局生效（清华为主、阿里云补缺）。
RUN (git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI \
      || git clone --depth 1 https://ghfast.top/https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI) \
    && pip install -r /opt/ComfyUI/requirements.txt

# 插件：WanVideoWrapper（Wan2.1/2.2 + InfiniteTalk + S2V 节点）与 GGUF 支持
RUN cd /opt/ComfyUI/custom_nodes \
    && (git clone --depth 1 https://github.com/kijai/ComfyUI-WanVideoWrapper.git \
        || git clone --depth 1 https://ghfast.top/https://github.com/kijai/ComfyUI-WanVideoWrapper.git) \
    && (git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git \
        || git clone --depth 1 https://ghfast.top/https://github.com/city96/ComfyUI-GGUF.git) \
    && (git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git \
        || git clone --depth 1 https://ghfast.top/https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git) \
    && pip install -r ComfyUI-WanVideoWrapper/requirements.txt \
    && pip install -r ComfyUI-GGUF/requirements.txt \
    && pip install -r ComfyUI-VideoHelperSuite/requirements.txt

# transformers 5.x wav2vec2 hidden_states 兼容补丁（InfiniteTalk 必需，2026-10-08 重建丢失后固化）
COPY patch_wav2vec.py /tmp/patch_wav2vec.py
RUN python /tmp/patch_wav2vec.py /opt/ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper/multitalk/wav2vec2.py

# sageattention >=2.2 才完整支持 Blackwell(sm_120)；装不上则运行时回退 PyTorch SDPA
RUN (pip install "sageattention>=2.2.0" \
      || pip install --index-url https://mirrors.aliyun.com/pypi/simple/ "sageattention>=2.2.0" \
      || pip install sageattention \
      || echo "WARN: sageattention 不可用，使用 SDPA 回退") \
    && pip install opencv-python-headless

WORKDIR /opt/ComfyUI
EXPOSE 8188
CMD ["python3", "main.py", "--listen", "0.0.0.0", "--port", "8188"]
