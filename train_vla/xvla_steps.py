# S4：X-VLA 的正式步數 = 讓訓練時間約等於 R 階段 SmolVLA 20,000 步的時間（R2 的規則），取整到千位，上限 100,000
# 用法：python course_ml/train_vla/xvla_steps.py（s4_queue.sh 在 2,000 步量測後執行；結果寫進 course_ml/outputs/s/xvla_steps.txt）
# 兩邊的 steps/s 都是 r_train_summary.py 用 log 時間戳算的「第 200 步之後」的平均（SmolVLA：R1 的 20,000 步；X-VLA：S4 的 2,000 步）
import json

smolvla = json.load(open("course_ml/outputs/r/smolvla_n50_s1000/train_summary.json"))
xvla = json.load(open("course_ml/outputs/s/xvla_2000/train_summary.json"))

t_smolvla = 20000 / smolvla["steps_per_s"]   # SmolVLA 走 20,000 步要幾秒
raw_steps = t_smolvla * xvla["steps_per_s"]  # 同樣的秒數 X-VLA 能走幾步
rounded = int(raw_steps / 1000 + 0.5) * 1000  # 取整到千位（四捨五入）
steps = rounded
if steps > 100000:
    steps = 100000

formula = (f"20,000 ÷ {smolvla['steps_per_s']}（SmolVLA steps/s，R1）= {t_smolvla:.0f} s；"
           f"{t_smolvla:.0f} s × {xvla['steps_per_s']}（X-VLA steps/s，S4 量測）= {raw_steps:.0f} 步；"
           f"取整到千位 {rounded}；上限 100,000 → **{steps} 步**")
open("course_ml/outputs/s/xvla_steps.txt", "w").write(str(steps))
open("course_ml/outputs/s/xvla_steps_formula.txt", "w").write(formula)
print(formula)
