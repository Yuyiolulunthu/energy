# energy vs memory optimal — experiment code

Reasoning 模型的 energy-optimal 壓縮配置會偏離 memory-optimal。這份 code 把
`experimental_design.md` 的 E0–E8 跑出來。

## 資料載入不出來？先跑 self-test

```
python -m em.tasks math      # 印出每個 level 的題數與幾個 gold，確認 MATH 載入
python -m em.tasks gpqa      # 確認 GPQA 載入
python -m em.tasks prefetch  # 在有網路的 login node 把兩個資料集抓進 HF cache
```

兩個常見原因：

1. **MATH 的 split**：`qwedsacf/competition_math` 鏡像只有一個 `train` split（12,500
   題，train+test 合併），沒有 `test`。loader 已改成自動挑存在的 split。若要純 test
   set，換成保留 split 的鏡像（程式碼註解有列）。少數沒標 level 的題會被丟掉。
2. **GPQA 是 gated**：先到 `huggingface.co/datasets/Idavidrein/gpqa` 接受條款，並
   `huggingface-cli login` 或設 `HF_TOKEN`，否則 401/403。

**離線節點**：先在 login node `python -m em.tasks prefetch`，compute node 再設
`export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` 從 cache 讀。

## 資料集與難度軸

數學題用 **MATH (Hendrycks et al., NeurIPS 2021)**。它每題帶 `level`（1–5）與
`type`（7 個科目），所以**難度是受控因子**，不是 emergent 性質——這讓 H3 從
「AIME vs GPQA 兩個點」升級成「crossover budget 隨 Level 單調移動」這種一張圖的
量化依賴關係（`results/e6/fig_h3_difficulty.png`）。

注意：Qwen3-8B/14B 開 thinking 大概會把 Level 1–3 在高 budget 打到天花板，真正有
解析度的是 **Level 4–5 與低 budget**。難度 × budget 是 2D 曲面，前緣活在那上面。

GPQA-Diamond 仍保留，當知識型 task，撐 H3 的 task-type 那半。AIME loader 也在，
可當比 L5 更難的可選 anchor（預設不跑）。

## 契約（動手前先確認）

`em/config.py` 是兩條 rig 的共用契約。三件事必須一致，否則 E3/E4 接不起來：

- `BUDGETS`：Rig-A 截斷的位置 == Rig-E 量能耗的 max_tokens cap。
- config id、seed 集合：兩邊同一份。
- E2 的能耗子集題目，是 E1 題庫的子集（同 id）；MATH 按 level 分層挑。

開跑前核三件外部事實（code 內已標 NOTE/CONFIRM）：

1. Qwen3 官方 AWQ 的 HF repo id。
2. MATH 鏡像 `qwedsacf/competition_math`：原始 `competition_math` 因 AoPS 來源的
   版權爭議從 HF 下架過，官方 repo 現在指這個 re-host。**確認它仍在、且你的使用
   情境 OK**（程式碼 MIT，題目本身有 AoPS 出處）。GPQA-Diamond 的 dataset id 同樣核一下。
3. memory paper 的 memory accounting 定義，對齊 `BYTES_PER_PARAM`。

## 執行順序

```
E0  sbatch slurm/e0_calibrate.sh      # gate: CV + prefix determinism
E1  sbatch slurm/e1_generate.sh       # array 0-7 (4 config x {math,gpqa}) 生 trace + 截斷
E2  sbatch slurm/e2_energy.sh math     # 單一長 job，整段持有 GPU
    sbatch slurm/e2_energy.sh gpqa
分析 sbatch slurm/analyze.sh           # E3/E4/E5 + MATH 各 level + E6 難度圖 + E7，CPU-only
```

E0 不過 determinism 就停下來修 vLLM 的 per-request seeding，別跑 E2。
全表前先 smoke test：`python -m em.e1_generate --config qwen3_8b_bf16 --task math --limit 4`。

## 國網沒有鎖頻

Rig-E 不依賴 clock lock。`telemetry.py` 並行記 SM clock / 溫度 / throttle 當
covariate，`e2_energy.py` 用 warmup 到熱穩態 + round-robin + 重複（預設 8 次）把
DVFS 漂移壓成共用噪音；idle 用「功率 × 窗長」扣，不是固定能耗。claim 因此 scope 在
default DVFS，位移併入 H3 的 hardware-dependence。

## 兩人分工

- Person A（評測/統計）：E1、truncate、E3、E7/E8、E6 的 task/難度半。
- Person B（系統/量測）：E0、E2、E5、E4、E6 的 hardware/size 半。
- 整合點 = MATH L4/8B mini-pilot 跑 E1+E2 幾個 budget 點算 E3 gap(A)，同時驗 schema。

## 資料 schema

兩邊都以 `(id, seed, config, task, level, budget)` 為 key。`level` 是 id 的屬性。
accuracy：`results/acc/acc_<task>_<config>.parquet`。
energy：`results/e2/energy_<task>.jsonl`（含 level 與 telemetry 欄位）。
