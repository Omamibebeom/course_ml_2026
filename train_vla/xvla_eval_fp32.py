# S4 的 X-VLA 評估：照原樣跑 lerobot-eval，只把 policy 輸出的動作從 bfloat16 轉成 float32（使用者 2026-12-14 決定）
# 原因：X-VLA 照官方設定用 bfloat16，lerobot_eval.py 第 337 行的 action.to("cpu").numpy() 不支援 bfloat16
# 模型照訓練時的 bfloat16 計算，只轉輸出的型別（bfloat16 轉 float32 不會失真）；旗標和 lerobot-eval 完全相同
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.scripts.lerobot_eval import main

select_action_bf16 = XVLAPolicy.select_action


def select_action_fp32(self, batch, **kwargs):
    # **kwargs：其他關鍵字參數（例如 noise）原樣傳給原本的 select_action
    return select_action_bf16(self, batch, **kwargs).float()


# 環境若用 spawn 開子程序會重新執行這個檔案，所以只在主程序替換並執行 lerobot-eval
if __name__ == "__main__":
    XVLAPolicy.select_action = select_action_fp32
    print("[xvla_eval_fp32] X-VLA select_action 的輸出轉成 float32")
    main()
