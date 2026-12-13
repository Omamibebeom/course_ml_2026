# S2：逐項比對 smolvla_noexpert（--policy.type=smolvla 加 load_vlm_weights=true）和 R 階段 SmolVLA（從 smolvla_base_mw 微調）
# 比四樣：config.json、train_config.json、前後處理（json 與正規化統計）、權重（分組比：視覺語言模型要完全相同，動作頭與投影層要不同）
# 用法（先 source course_ml/env_mw.sh）：
#   python course_ml/train_vla/s2_compare.py <smolvla_base_mw> <R 的 pretrained_model> <noexpert 的 pretrained_model>
import json
import sys

from safetensors.torch import load_file

base_dir = sys.argv[1]
r_dir = sys.argv[2]
s_dir = sys.argv[3]


def flatten(d, prefix=""):
    # 把巢狀的字典與串列攤平成 {"a.b.0": 值}，才能逐項比對
    out = {}
    items = d.items() if isinstance(d, dict) else enumerate(d)  # 字典用 key，串列用編號
    for key, value in items:
        if isinstance(value, (dict, list)) and len(value) > 0:
            out.update(flatten(value, prefix + str(key) + "."))
        else:
            out[prefix + str(key)] = value
    return out


# 1. 設定檔與前後處理的 json：只印不同的項目
for name in ["config.json", "train_config.json", "policy_preprocessor.json", "policy_postprocessor.json"]:
    r = flatten(json.load(open(r_dir + "/" + name)))
    s = flatten(json.load(open(s_dir + "/" + name)))
    print("==", name, "| R", len(r), "項 | noexpert", len(s), "項")
    for key in sorted(set(r) | set(s)):
        if r.get(key, "(沒有)") != s.get(key, "(沒有)"):
            print("  不同:", key, "| R:", r.get(key, "(沒有)"), "| noexpert:", s.get(key, "(沒有)"))

# 2. 正規化統計（mean、std 等）：每個張量要完全相同
for name in ["policy_preprocessor_step_5_normalizer_processor.safetensors",
             "policy_postprocessor_step_0_unnormalizer_processor.safetensors"]:
    r = load_file(r_dir + "/" + name)
    s = load_file(s_dir + "/" + name)
    n_same = 0
    for key in r:
        if key in s and r[key].shape == s[key].shape and bool((r[key] == s[key]).all()):
            n_same += 1
    print("==", name, "| R", len(r), "個張量 | noexpert", len(s), "個 | 完全相同", n_same)

# 3. 權重：noexpert 分別和 smolvla_base_mw（R 的起點）、R 的最後 checkpoint 比
s = load_file(s_dir + "/model.safetensors")
for ref_name, ref_dir in [("smolvla_base_mw", base_dir), ("R 最後 checkpoint", r_dir)]:
    ref = load_file(ref_dir + "/model.safetensors")
    print("== 權重：noexpert 對", ref_name, "| 鍵數", len(s), "對", len(ref))
    groups = {}   # 組名 → [鍵數, 完全相同的鍵數, 參數量, dtype 集合]
    for key in sorted(set(s) | set(ref)):
        if key.startswith("model.vlm_with_expert.vlm."):
            group = "vlm（視覺語言模型）"
        elif key.startswith("model.vlm_with_expert.lm_expert."):
            group = "lm_expert（動作專家）"
        else:
            group = key.split(".")[1]   # model.state_proj.weight → state_proj
        if group not in groups:
            groups[group] = [0, 0, 0, set()]
        groups[group][0] += 1
        if key not in s or key not in ref:
            print("  只有一邊有:", key)
            continue
        groups[group][2] += s[key].numel()
        groups[group][3].add(str(s[key].dtype) + "/" + str(ref[key].dtype))
        if s[key].shape == ref[key].shape and bool((s[key] == ref[key]).all()):
            groups[group][1] += 1
    for group in groups:
        n_keys, n_same, n_params, dtypes = groups[group]
        print(f"  {group}: 鍵 {n_keys}、完全相同 {n_same}、參數 {n_params:,}、dtype(noexpert/對照) {sorted(dtypes)}")
