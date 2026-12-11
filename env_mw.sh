# 機器 A（DAL-WorkStation-9950X，WSL2）課程專題（Meta-World）專用。用法：source course_ml/env_mw.sh
# 內容比照 scripts/env_a.sh，只把啟用的環境換成 lerobot-mw；原因見 machines/DAL-WorkStation-9950X.md 的「~/.bashrc 的影響」

# 清掉 ~/.bashrc 載入的 ROS 2 與別人 venv 的設定，避免混進 lerobot 環境
unset PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV CMAKE_PREFIX_PATH AMENT_PREFIX_PATH

# PATH 只留系統路徑和 WSL 的 GPU 工具路徑（nvidia-smi 在 /usr/lib/wsl/lib）
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib

# Hugging Face 的快取與登入資訊放在這個計畫自己的資料夾，不碰 ~/.cache/huggingface
export HF_HOME=$HOME/vla-work/hf_cache

# pip 下載的快取也放在這個計畫的資料夾，不寫進別人在用的 ~/.cache/pip
export PIP_CACHE_DIR=$HOME/vla-work/pip_cache

# torchvision 下載的預訓練權重（ACT 的 ResNet18 骨幹，R 階段）也放在這裡，不寫進 ~/.cache/torch
export TORCH_HOME=$HOME/vla-work/torch_cache

# MuJoCo 繪圖用 EGL（不需要視窗）；K2 實測這台實際由 Mesa 的 llvmpipe 在 CPU 上繪圖，比改走 d3d12 的 GPU 快
export MUJOCO_GL=egl

# 載入 conda 指令（不經過 conda init，所以不需要改 ~/.bashrc）
source $HOME/vla-work/miniforge3/etc/profile.d/conda.sh

conda activate lerobot-mw
