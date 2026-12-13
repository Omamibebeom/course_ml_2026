# S1：確認 lerobot-eval 的 --policy.n_action_steps 能覆寫 checkpoint 裡的設定（只用 CPU，不跑評估）
# 用法：在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後，python course_ml/train_vla/s1_check_override.py
# 做法：用 lerobot-eval 同一個參數解析流程（parser.wrap + EvalPipelineConfig）讀設定，再用同一個 make_policy 建出策略，
#   印出 config 的 n_action_steps，以及 reset() 後動作佇列的長度上限（推論時每段實際執行的步數）
import sys

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.policies.factory import make_policy

TASKS = "reach-v3,button-press-v3,drawer-open-v3,door-open-v3,bin-picking-v3,hammer-v3,box-close-v3,pick-place-v3,assembly-v3,shelf-place-v3"
RESULT = {}


@parser.wrap()
def check(cfg: EvalPipelineConfig):
    policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
    policy.reset()
    if cfg.policy.type == "act":
        maxlen = policy._action_queue.maxlen
    else:
        maxlen = policy._queues["action"].maxlen
    RESULT["line"] = (f"{cfg.policy.type}: chunk_size {cfg.policy.chunk_size} | config n_action_steps "
                      f"{policy.config.n_action_steps} | action queue maxlen after reset {maxlen}")


for model, nas in [("act", None), ("act", 25), ("smolvla", None), ("smolvla", 10)]:
    sys.argv = ["lerobot-eval", f"--policy.path=course_ml/outputs/r/{model}_n50_s1000/train/checkpoints/last/pretrained_model"]
    if model == "smolvla":
        sys.argv.append('--rename_map={"observation.image": "observation.images.camera1"}')
    if nas is not None:
        sys.argv.append(f"--policy.n_action_steps={nas}")
    sys.argv += ["--env.type=metaworld", f"--env.task={TASKS}", "--eval.n_episodes=20", "--eval.batch_size=5",
                 "--seed=1000", "--policy.device=cpu", "--output_dir=/tmp/s1_check_override"]
    check()
    print(f"override {nas}: {RESULT['line']}")
