# Evaluation image for AdvAttackDet (IROS 2022): released model, KITTI 2015, no training.
#
# Build:  docker build -t advattackdet:demo .
#         (NVIDIA Pascal cards: add --build-arg CUDA=cu102, see docker/REPLICATION_LOG.md)
# Data:   docker run --rm --user "$(id -u):$(id -g)" -v <data>:/data advattackdet:demo python docker/fetch_data.py
# Run:    docker run --rm --init --gpus all --shm-size=1g --user "$(id -u):$(id -g)" \
#             -v <data>:/data -v <out>:/out advattackdet:demo
# The default command evaluates the clean images and the rows named in ROWS
# (default "gaussian saltandpepper fgsm") at strengths 1 2 4 8 16 32, then compares with the paper.
# Cells that are already in <out>/per_image are not computed again.
FROM python:3.8-slim-bullseye

# cu111 is the build of the authors' environment.yml
ARG CUDA=cu111
RUN pip install --no-cache-dir \
        torch==1.8.2+${CUDA} torchvision==0.9.2+${CUDA} \
        -f https://download.pytorch.org/whl/lts/1.8/torch_lts.html \
        numpy==1.21.2 scipy==1.7.3 pillow==8.3.1 matplotlib==3.5.1 pandas==1.4.1 \
        opencv-contrib-python-headless==4.5.5.62 gdown==5.2.0

COPY . /opt/AdvAttackDet
ENV PYTHONPATH=/opt/AdvAttackDet PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg MPLCONFIGDIR=/out/.mpl HOME=/out OUT_DIR=/out DATA_DIR=/data \
    IFN_DIR_DATASET=/data/Dataset IFN_DIR_CHECKPOINT=/data/weights
RUN mkdir -p /out && chmod 777 /out
WORKDIR /opt/AdvAttackDet
USER 1000:1000
CMD ["bash", "docker/run_demo.sh"]
