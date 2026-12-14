# 機器 B的共用環境：conda 環境 lerobot（11/13 建好：lerobot 0.7.0、torch 2.13.0+rocm10.0.0）與 HF 快取位置
source $HOME/hong-vla-work/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
export HF_HOME=$HOME/hong-vla-work/hf_cache
# 不帶 Hugging Face 登入資訊（這台沒有登入，公開資料集與權重也不需要）
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
