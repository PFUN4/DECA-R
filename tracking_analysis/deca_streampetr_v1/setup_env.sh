#!/bin/bash
# StreamPETR environment, exactly the versions of its docs/setup.md, built on the CPU workspace (no GPU needed to build).
# Run by the user:  bash /home/local/data/friday/deca_streampetr_v1/setup_env.sh 2>&1 | tee /home/local/data/friday/deca_streampetr_v1/setup_env.log
# CUDA ops are compiled for the A100 (sm_80) with nvcc 11.1 from conda-forge and gcc 9 (nvcc 11.1 rejects the system gcc 11).
set -eo pipefail
F=/home/local/data/friday; ENV=$F/envs/streampetr; TP=$F/third_party; DL=$F/downloads/streampetr
source /opt/conda/etc/profile.d/conda.sh

# 1. env: Python 3.8, nvcc 11.1, gcc/g++ 9
[ -d $ENV ] || mamba create -y -p $ENV -c conda-forge python=3.8 cudatoolkit-dev=11.1.1 gcc_linux-64=9 gxx_linux-64=9
conda activate $ENV
export CUDA_HOME=$ENV CC=$(ls $ENV/bin/x86_64-conda*-linux-gnu-gcc | head -1) CXX=$(ls $ENV/bin/x86_64-conda*-linux-gnu-g++ | head -1)
export FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=4   # compiling shares the 50 GB memory limit with the running experiments
nvcc --version | tail -2; $CC --version | head -1

# 2. packages, versions from StreamPETR docs/setup.md
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.6.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
pip install mmdet==2.28.2 mmsegmentation==0.30.0

# 3. mmdetection3d v1.0.0rc6 (compiles its CUDA ops)
mkdir -p $TP
[ -d $TP/mmdetection3d ] || git clone https://github.com/open-mmlab/mmdetection3d.git $TP/mmdetection3d
(cd $TP/mmdetection3d && git checkout v1.0.0rc6 && pip install -e .)

# 3b. numba: mmdet3d rc6 pins numba 0.53 (numpy <= 1.20), but nuscenes-devkit 1.1.11 needs numpy >= 1.22; 0.57.1 supports both py3.8 and numpy 1.21-1.24
pip install numba==0.57.1
# numpy 1.24 removed np.int (used by networkx 2.2, mmdet3d rc6, StreamPETR); 1.23.5 keeps it and satisfies nuscenes-devkit/numba/scipy
pip install numpy==1.23.5
# StreamPETR imports IPython (debug helper) in its sampler module; 8.12 is the last line supporting python 3.8
pip install "ipython<8.13"
# fvcore: imported by the EVA-ViT backbone module, which the plugin loads unconditionally (only missing module in a static scan of projects/)
pip install fvcore

# 4. flash-attn 0.2.2 (documented as optional; the chosen config uses it)
pip install flash-attn==0.2.2 || echo "FLASH-ATTN FAILED: tell Claude (the docs allow running without it)"

# 5. StreamPETR source (commit recorded) and the released checkpoint, each in its own folder
[ -d $TP/StreamPETR ] || git clone https://github.com/exiawsh/StreamPETR.git $TP/StreamPETR
# workspace links (StreamPETR configs inherit ../../../mmdetection3d/configs/_base_/...)
W=$F/deca_streampetr_v1; for d in projects tools; do [ -e $W/$d ] || ln -s $TP/StreamPETR/$d $W/$d; done; [ -e $W/mmdetection3d ] || ln -s $TP/mmdetection3d $W/mmdetection3d
(cd $TP/StreamPETR && git rev-parse HEAD | tee $F/deca_streampetr_v1/streampetr_commit.txt)
mkdir -p $DL
[ -f $DL/stream_petr_vov_flash_800_bs2_seq_24e.pth ] || wget -q -P $DL https://github.com/exiawsh/storage/releases/download/v1.0/stream_petr_vov_flash_800_bs2_seq_24e.pth
[ -f $DL/stream_petr_vov_flash_800_bs2_seq_24e.log ] || wget -q -P $DL https://github.com/exiawsh/storage/releases/download/v1.0/stream_petr_vov_flash_800_bs2_seq_24e.log
sha256sum $DL/* | tee $F/deca_streampetr_v1/downloads.sha256

# 6. import check (CPU), from a neutral folder: PCP-MV/ has its own mmdet3d/ (BEVFusion fork) that would shadow the install
cd /tmp
python -c "import torch, mmcv, mmdet, mmdet3d; print('torch', torch.__version__, 'mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'mmdet3d', mmdet3d.__version__)"
python -c "import flash_attn; print('flash_attn', flash_attn.__version__)" || true
echo "SETUP DONE"
