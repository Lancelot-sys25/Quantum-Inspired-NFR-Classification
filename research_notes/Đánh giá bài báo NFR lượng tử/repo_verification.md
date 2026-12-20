# Kiểm chứng repo ↔ bản thảo journal (Quantum-Inspired NFR, draft v0.3, 18/12/2026)

Phạm vi: đối chiếu số liệu/claim trong `paper/journal/main.tex` với file kết quả thô trong repo `/home/user/Quantum-Inspired-NFR-Classification` (commit `2855da7`). Nguồn = đường dẫn file repo (không có URL web). Tôi tính lại từ CSV bằng pandas/scipy (không dựa vào văn bản bài báo).

Kết quả chung: **mọi số trong Table 1–8 và các số chính trong text đều khớp file kết quả** (sai lệch ≤ làm tròn). Điểm yếu không nằm ở "số giả" mà ở (i) thiết kế so sánh (selection bias, baseline không tune, so sánh erasure bất đối xứng, quantum model 2-D bị hạn chế cấu trúc), (ii) khoảng trống tái lập (data thô không có trong repo, mô phỏng recoverability không có script, 2/7 test cần torch, không có script chạy ext_*), (iii) vài câu overclaim so với chính tiêu chí 0.95 của bài.

Ghi chú tiền đề: `paper/journal/main.tex` và `references.bib` **giống hệt** bản LaTeX v0.3 được gửi kèm (diff rỗng). Header comment của main.tex vẫn ghi "DRAFT v0.1 (13 Dec 2026)" trong khi `\date` là v0.3 (lỗi nhỏ).

---

## 1. Bảng 1 (full-data Macro-F1) và số fold thực chạy

### Takeaway
Tất cả số Table 1 khớp `reports/ext_a/full/*_folds.csv` (tính lại mean macro_f1 theo model). NICE/PROMISE_exp thực sự là 10×10 = 100 fold/model; ISO là 3×10 = 30 fold/model — đúng như bài viết.

### Cited Findings
- NICE/mpnet: `dm_k3_iso_projector` 0.692, `emb_logreg` 0.689, `tfidf_svm` 0.618, `fisat_hybrid_tfidf` 0.618 (0.6178), `dm_k1_fisat` 0.576, `dm_k3_iso_closedform` 0.651 — `reports/ext_a/full/nice_full_all-mpnet-base-v2_folds.csv` (1200 dòng = 12 model × 100 fold; repeat∈0..9, fold∈0..9).
- NICE/Qwen-mean: projector 0.700, `dm_k3_iso` 0.695, LR 0.690, SVM 0.673, `dm_k1_fisat` 0.548 — `nice_full_mean-Qwen3-Embedding-0.6B_folds.csv` (700 dòng = 7 model × 100). NICE/Qwen-st projector 0.691, SVM 0.696 — `nice_full_st-Qwen3-Embedding-0.6B_folds.csv`.
- Các dòng `k5_iso`, `data_projector`, `closedform` của Qwen không nằm trong `full/` mà ở `reports/ext_a/extra/` (k5 Qwen-mean 0.694, Qwen-st 0.692; data_projector 0.692/0.686; closedform 0.644/0.648) — khớp bảng. (Cấu trúc thư mục full/ vs extra/ làm khó người kiểm: Table 1 ghép từ 2 thư mục.)
- PROMISE_exp/Qwen-mean: projector 0.692, LR 0.722, `dm_k3_iso` 0.707, `dm_k5_iso` 0.711; **footnote Qwen-st projector 0.689, LR 0.715 có thật** (`promise_exp_full_st-Qwen3-Embedding-0.6B_folds.csv`). PROMISE mpnet: TF-IDF 0.634, FISAT hybrid 0.621, `dm_k1_fisat` 0.581 (khớp, dấu † "same folds, from mpnet run").
- ISO (mpnet, 30 fold/model): sub-char projector 0.601, LR 0.597, SVM 0.596, `dm_k3_iso` 0.591, TF-IDF 0.569, FISAT 0.559, `dm_k1_fisat` 0.440; char projector 0.777, LR 0.769, TF-IDF 0.766, FISAT 0.763, `dm_k1_fisat` 0.652 — `iso25010_{subc,char}_full_st-all-mpnet-base-v2_folds.csv` (270 dòng = 9 model × 30). n=4113 (27 nhãn) và 4144 (7 nhãn) khớp `*_metadata.json`.
- Bayes: `dm_k3_iso` vs `fisat_hybrid_tfidf`: NICE diff 0.0632, P(better)=0.9756, corrected p=0.0198; PROMISE 0.0642, P=0.9538, p=0.0468 — `nice_full_all-mpnet-base-v2_bayes.csv`, `promise_exp_full_all-mpnet-base-v2_bayes.csv` (khớp "+0.063, P=0.98, p=0.02" và "+0.064, P=0.95, p=0.047"). `dm_k1_fisat` vs `dm_k3_iso` NICE/Qwen-mean = 0.695−0.548 = 0.147 khớp "−0.147".
- Công thức `correlated_bayesian_ttest` (`src/quantum_re_nfr/stats.py`): var scale (1/n + ρ/(1−ρ)), ρ = n_test/(n_train+n_test) → đúng Nadeau–Bengio/Benavoli. Pilot report ghi từng sửa bug hệ số này trước khi chạy bản đầy đủ (`docs/journal_extension_pilot_report.md`, mục "Lưu ý về kiểm định").

### Inferences
- "Credible" = P(better) ≥ 0.95: PROMISE vs FISAT là 0.9538 — sát ngưỡng; không có hiệu chỉnh đa so sánh cho hàng chục cặp (ext_a_run.py so projector/`dm_k3_iso` với mọi model × 7+ cấu hình).
- Table 1 "dm_k1_fisat" không phải mô hình hội nghị: nó chỉ là hình học rank-1 trên embedding mới (0.576), còn mô hình hội nghị tốt nhất là hybrid TF-IDF+SVM (0.618). Bài đã nói rõ ở §1 nhưng Proposition 1/abstract ("conference model is the special case k=1") chỉ đúng cho *điểm cos²*, không cho hybrid SVM/interference.

### Gaps
- Dữ liệu thô (NICE, PROMISE_exp, ISO xlsx) **không có** trong repo (`data/raw/` chỉ có `.gitkeep`) → không chạy lại được mô hình; chỉ tính lại được từ fold CSV. Đây là lựa chọn có chủ ý (README nói tải bằng script), nhưng `scripts/download_datasets.py` **không** tải bộ ISO (grep không có "iso"/"mendeley"); ISO phải tải tay theo `data/README.md`.
- Con số "28 texts" bị loại vì trùng NICE: không kiểm được (không có data). Code `load_iso25010` (`src/quantum_re_nfr/datasets.py`) chỉ loại `source == "PROMISE"` và text trùng NICE sau chuẩn hóa chữ-số; **không khử trùng lặp trong nội bộ ISO** và không kiểm trùng ISO↔PROMISE_exp (corpus ISO có nguồn "PROMISE_exp" theo chính bài). Trùng nội bộ giữa train/test fold có thể làm tăng điểm ISO; chưa được kiểm.

---

## 2. Bảng 2 (few-shot), Bảng 3 (hierarchical Bayes)

### Takeaway
Khớp hoàn toàn. Few-shot đúng 10 repeat × 3 mức n; threshold cố định 0.5. Lợi thế n≤2 là thật trong dữ liệu nhưng chỉ ở 4 cấu hình không độc lập và P(δ0>0) = 0.89–0.93 (<0.95), đúng như bài tự thừa nhận.

### Cited Findings
- n≤2 projector: NICE mpnet 0.472, Qwen-mean 0.484 (bài 0.483 trong pilot doc, 0.484 trong bài do làm tròn 0.4835), Qwen-st 0.487, ISO 0.343; `dm_k3_iso` 0.403/0.425/0.420/0.278; `dm_k3_data` 0.359/0.391/0.378/0.272; LR 0.356/0.398/0.379/0.273; SVM 0.363/0.400/0.383/0.267; TF-IDF 0.239/0.117; SetFit 0.412 (n≤2), 0.543 (n≤5), 0.576 (n≤10); projector n≤5/n≤10 Qwen-mean 0.537/0.577 — `reports/ext_a/full/nice_fewshot_*_folds.csv`, `iso25010_subc_fewshot_*_folds.csv`, `extra/*fewshot*`. Mỗi (shots, model) có đủ 10 repeat.
- 2×2: `dm_k3_data_projector` 0.343/0.360/0.325/0.261 — `reports/ext_a/extra/*fewshot*_folds.csv` (khớp bảng).
- Macro-AP n≤2: projector 0.535/0.555/0.549/0.379 luôn cao nhất, SetFit 0.492 (mpnet) — "Macro-AP shows same ordering" đúng. n_train thực = 17.8 (NICE), 43.5 (ISO) mẫu.
- Hierarchical (Table 3): mọi δ0, khoảng 95%, P(δ0>0), P(better/ROPE/worse) khớp `reports/ext_a/hierarchical_fewshot.csv` (vd LR n≤2: +0.0905 [−0.0775, 0.26], 0.8854, 0.786/0.043/0.171; SetFit +0.0644 [−0.295, 0.40], 0.655; `dm_k3_data_projector` +0.1178, 0.933). Script: `scripts/ext_a_hierarchical.py`.
- Margin text: +0.060…+0.075 vs SetFit, +0.070…+0.116 vs LR, +0.071…+0.113 vs `dm_k3_data` đúng (tính từ `mean_diffs`).

### Inferences
- **Selection bias**: pilot report ghi "projector đang tốt nhất (+0.02) → nên đưa projector thành mô hình chính và chạy 10×10 để xác nhận" và "dùng Qwen-mean làm encoder chính (tốt nhất trên NICE)" (`docs/journal_extension_pilot_report.md`). Tức biến thể/encoder được chọn sau khi xem kết quả trên NICE, rồi "xác nhận" trên cùng 381 câu NICE (và cùng bộ chia). Không có holdout độc lập cho việc chọn cấu hình; ISO là bộ duy nhất độc lập nhưng cho ra margin yếu (n≤5, n≤10 projector thua LR/`dm_k1_iso`).
- **Baseline tuning không công bằng**: LR `C=1.0`, LinearSVC mặc định (`scripts/ext_a_run.py` dòng ~60), SetFit 1 epoch/20 iteration, không grid-search; mô hình đề xuất có ~9 biến thể + siêu tham số (λ_iso=0.3, l2=0.1, lr=0.01, 200 epoch, pos_weight≤50, β=1) tinh chỉnh qua pilot trên cùng dữ liệu (Table 4 cũng thử λ). Few-shot dùng ngưỡng 0.5 cố định: xác suất của DM được Platt-calibrate với class_weight, SVM dùng `sigmoid(decision_function)` → ngưỡng 0.5 thiên vị mô hình có calibration tốt; bài đã thừa nhận và dùng Macro-AP để đối chiếu (AP khớp thứ tự).
- **Baseline thiếu**: lợi thế n≤2 đến từ mô tả ISO (kiến thức nhãn). LR/SVM/SetFit không nhận mô tả ISO nào; thiếu baseline công bằng như (a) thêm 3 mô tả ISO làm mẫu huấn luyện giả cho LR/SVM/SetFit, (b) zero-shot nearest-ISO-description (đã tính ARI nhưng không báo F1). Kết luận "ISO knowledge encoded as subspace" chưa tách khỏi "ISO knowledge nói chung".
- Hierarchical: 3 cấu hình NICE dùng cùng 381 câu, cùng split (chỉ đổi encoder) → không độc lập; mô hình phân cấp coi như 4 "dataset". δ0 khoảng 95% đều chứa 0. Bài gọi là "consistent trend" — hợp lý, nhưng RQ1 "consistently best at two examples" mạnh hơn bằng chứng.
- Abstract nói "best in all four configurations (pooled +0.09 …, P≈0.9)": số đúng, nhưng "P(δ0>0)≈0.9" so với tiêu chí tự đặt 0.95 → chưa đạt (bài có nói ở §6.2).

### Gaps
- SetFit chỉ chạy 1 lần trên mpnet (`nice_fewshot_all-mpnet-base-v2`, `setfit=True`) và dùng lại cho cột Qwen (hợp lệ vì split chỉ phụ thuộc y + seed; bài ghi chú). Không chạy SetFit cho ISO → hierarchical vs SetFit chỉ 3 cấu hình.

---

## 3. Bảng 4/5 (ERASER, sub-sense ARI)

### Takeaway
Khớp. ARI 0.011/0.109/0.258/0.264 đúng; nhưng ARI "≈ ngẫu nhiên" của mô hình mặc định một phần là hiện tượng suy biến (một sub-sense nuốt hết → ARI = 0 theo định nghĩa).

### Cited Findings
- ERASER (n=315, NICE Qwen-mean): projector intrinsic 0.2235/0.2333, occlusion 0.3357/0.1950, random 0.1013/0.4413; density intrinsic 0.2185/0.1723, random 0.0814/0.3963; LR 0.2927/0.1845, random 0.1108/0.4607 — `reports/ext_a/eraser/eraser_summary.csv`. Wilcoxon intrinsic vs random tính lại: projector comp p=5.8e-43, suff p=1.3e-49; density 3.3e-46 / 2.0e-48 → "p<1e-40" đúng.
- Tradeoff (mean 3 seed) tính lại từ `reports/ext_a/subsense_tradeoff.csv`: ISO closedform F1 0.621/AP 0.751/k_eff 2.918/ARI 0.230; default (λ=0.1) 0.718/0.842/1.803/**0.011**; frozen 0.721/0.842/2.918/0.109; λ=1 0.696/…/2.357/0.171; λ=1 frozen 0.684/…/2.918/0.202; λ=10 0.646/…/2.751/**0.258**. NICE: 0.601/0.705/2.813; 0.702/0.785/1.889; 0.705/0.785/2.813; 0.667; 0.660; 0.632 — khớp Table 4.
- Nearest-ISO-description ARI 0.264, random 0.001 (21 nhãn-seed mean) — `reports/ext_a/subsense_validity.csv`. Max-weight 0.772 (NICE)/0.800 (ISO) khớp "0.77–0.80" (`subsense_concentration.csv`).

### Inferences
- `subsense_validity.csv` cho thấy dòng "refined / dm_subsense" nhiều nhãn ARI = 0.0 chính xác (mọi mẫu rơi vào 1 sub-sense) → ARI = 0 là suy biến, không phải "gần ngẫu nhiên"; diễn giải "ARI 0.011, close to random" nên đổi thành "collapsed". ARI chỉ tính trên 3 seed, 6 characteristic (21 cặp nhãn-seed), không có CI.
- 315 cặp (requirement, nhãn đúng) lấy từ 3 lần chia 80/20 → cùng câu xuất hiện nhiều lần và câu đa nhãn xuất hiện nhiều lần: Wilcoxon coi là độc lập (pseudo-replication) → p<1e-40 quá lạc quan (kết luận định tính vẫn đúng).
- Text nói "comprehensiveness +0.12…+0.14": đúng cho 2 mô hình DM (0.137, 0.122), LR là +0.18 (không nêu).

### Gaps
- Figure `fig_subsense_reg.pdf` (2 requirement Security): có file trong `paper/journal/`, script `scripts/ext_a_subsense_figure.py`; không kiểm hình.

---

## 4. Direction B (Table 6, 50,400 phản hồi)

### Takeaway
Raw data khớp từng con số. Nhưng thiết kế/phân tích có 4 điểm yếu thực chất (xem Inferences): truncation `num_predict=8`, mô hình lượng tử 2-D bị hạn chế cấu trúc ở so sánh item-level, claim mô phỏng recoverability không có script, và mô tả tập item ("8 carrying both") sai ở 4/5 cặp.

### Cited Findings (tính lại từ `experiments/direction_b/llm_responses.csv`)
- 50,400 dòng (pandas `len`; file có 56,085 dòng text vì `raw` đa dòng). 6 model × 8,400; AB 14,400, BA 14,400, CONJ 21,600 (step 1/2/3: 21,600/21,600/7,200). `value` NaN = **568** (mistral:7b CONJ 286 + BA 23 + AB 2; phi4-mini CONJ 257) → 543 CONJ + 25 AB/BA: khớp "568, mostly CONJ from mistral & phi4-mini".
- Cặp AB/BA đầy đủ: n = 14,375; Δ_A = −0.1152, Δ_B = −0.0277, q = +0.0117 (tính độc lập bằng pivot) = Table 6 (−0.115, −0.028, 0.012). Theo cặp: Δ_A −0.074/−0.203/−0.036/−0.100/−0.160 và q +0.016/+0.086/−0.036/−0.036/+0.028 khớp; CI từ `reports/ext_b/order_effects_qq.csv` (vd q operability|maintainability [0.029, 0.145]; performance|scalability [−0.064, −0.005]).
- Theo model (order_effects_qq.csv): Δ_A llama −0.229, phi4 −0.212, qwen7b −0.029, gemma +0.007; q gemma −0.144, phi4 +0.103, qwen3b +0.077, qwen7b −0.003, mistral −0.016 — khớp text (llama q=+0.052 không được nêu).
- Conjunction: 6,868 bộ ba hợp lệ; tỷ lệ rating(A∧B) > min = 72.19%, mean excess 26.67 (khớp "72.2%, 26.7"); theo model: gemma 96.2%, llama 86.2%, mistral 77.9%, phi4 74.5%, qwen7b 64.6%, qwen3b 34.9% (khớp 96/86/78/75/65/35). Ties (excess=0) = 21.1%, excess<0 = 6.7%.
- BIC (pooled & model, 35 fit; `reports/ext_b/model_comparison.csv`): saturated_order_dependent 25, classical 10, quantum 0 → khớp. AIC: saturated 30, classical 5 (bài không nêu). Quantum BIC − best = 1054/1047/1119/487/1254 (khớp "490–1,250"); Availability|Fault tol.: 8,390 vs 7,337 khớp.
- Item-level (`item_level_model_comparison.csv`, 35 fit): BIC indep_item_order 31, indep_item 3, saturated_item 1; AIC indep_item_order 29, saturated_item 6; quantum_item tệ nhất ở cả 5 pooled fit (13/35 nếu tính cả per-model); Availability|FT BIC 6,356 vs 4,660 (6355.6 vs 4660.1) khớp. Shift logit A +0.34…+0.95; B +0.91, +1.05, và −0.31/−0.88/−0.48 — `item_level_order_shifts.txt` (khớp).
- Mixed-effects (`mixed_order_effect.csv`): all +0.832 logit [0.776, 0.888], OR 2.30; theo cặp OR 1.24, 8.56, 0.59, 5.86, 1.89 ("1.24–8.56, một cặp 0.59" đúng); theo model: gemma 0.018, llama 5.8, mistral 1.32, phi4 19.2, qwen3b 8.6, qwen7b 1.77 ("1.32 … 19.2" đúng). N = 28,775 = 28,800 − 25 NaN (AB/BA).
- Items (`experiments/direction_b/items.csv`): 120 item, 5 cặp × 24. Số item mang **cả hai nhãn gold** theo cặp = 6, 4, 6, 5, 8 (tổng 29/120), thay vì "8 carrying both" cho mỗi cặp (40/120). Bài có câu "topped up round-robin when a stratum was short" nhưng không nêu số thực; pilot doc nói rõ NICE chỉ có 4–5 câu hai nhãn cho 2 cặp.

### Inferences
- **Truncation**: `scripts/ext_b_llm_survey.py` đặt `num_predict: 8`. Các `raw` lỗi là câu dài bị cắt (vd `Requirement: "The system should be`) → 568 lỗi là artefact của giới hạn 8 token + model nhại lại đề bài, không phải "không đọc được" ngẫu nhiên; loại bỏ có tính hệ thống theo model/điều kiện (missing not at random), ảnh hưởng ước lượng conjunction (mistral/phi4) — bài ghi "mostly 0–100 ratings from mistral & phi4-mini" nhưng không nêu nguyên nhân/khắc phục.
- **Parse**: `parse_yes_no` coi bất kỳ chuỗi bắt đầu bằng "no" (vd "Not …", "Normally") là 0; `parse_rating` lấy số nguyên đầu tiên trong chuỗi (có thể là số trong câu nhại). Chưa audit.
- **So sánh mô hình không cân**: `quantum_item` có 1 tham số trạng thái θ_i/item (n+2 tham số, 2-D thực), nên hai biên P(A yes)=cos²(θ_i−α), P(B yes)=cos²(θ_i−β) bị ràng buộc cùng 1 θ_i; còn `indep_item` có 2 tham số/item (2n). Một item "chỉ nhãn A" cần P(A)≈1, P(B)≈0 — khó nhưng được; item hai nhãn cần cả hai cao — mô hình 2-D rank-1 với α,β dùng chung khó biểu diễn. Tức "quantum fits worse" một phần là do lựa chọn mô hình lượng tử tối giản (2-D, chung projector, 1 tham số/item), chưa phải phép thử công bằng của "quantum probability" tổng quát (cần chiều ≥3 hoặc phức, projector theo item, hoặc số tham số/item ngang nhau). Bài có nói "minimal quantum model" ở §Discussion nhưng RQ3/abstract kết luận "quantum models fit worse than classical ones".
- **Mô phỏng recoverability**: bài nói "On data simulated from quantum_item, the fitting selects quantum_item by BIC margin >800". Con số 800 chỉ xuất hiện trong `docs/journal_extension_pilot_report.md` (§5.3); **không có script/log** mô phỏng trong `scripts/` hay `reports/` (grep "simulat/recover/800" chỉ ra pilot report). Claim không tái lập được.
- **Độc lập**: 10 sample cùng 1 model không độc lập; seed Ollama = `sample*1009 + step` (giống nhau giữa các item/model cùng sample) → nhiễu lấy mẫu tương quan; CI per-model gần như suy biến (ví dụ gemma3:4b `order_a` CI [0.042, 0.042]). Bài nói per-model CI optimistic, dùng pooled — pooled CI cũng chỉ cluster theo 60 participant, không cluster theo item (120 item chung).
- **Conjunction**: "fallacy" = rating(A∧B) > min(rating A, rating B) trong cùng hội thoại, rating 0–100 "how likely it concerns" (độ liên quan, không phải xác suất sự kiện); với item gold có cả hai nhãn, "both" > min không nhất thiết là ngụy biện. Không có điều kiện kiểm soát (vd nhiễu rating làm min giảm → regression/noise) — tỷ lệ 72% có thể phần lớn do noise + anchoring trong hội thoại. Đây là diễn giải, không phải sai số liệu.
- QQ: pooled q = 0.012 CI chứa 0 nhưng 2/5 cặp CI loại 0; 3/6 model |q| > 0.07 — bài nêu trung thực.

### Gaps
- Phiên bản/digest của 6 model Ollama và phiên bản Ollama không được lưu (README Direction B liệt kê tên model, không có digest). Raw response được lưu nên phân tích tái lập được, nhưng việc thu thập lại sẽ không cho cùng đầu ra.
- Trạng thái "human study": không có dữ liệu người (README ghi chưa); bài phù hợp (ethics: no human participants).

---

## 5. Direction C (Table 7, ISO replication, 1.5B, self-explanation Table 8)

### Takeaway
Số khớp từng chữ số. Yếu điểm lớn: một seed duy nhất (42), 5 fold (3 fold cho 1.5B và ISO, ISO chỉ 4 epoch), head log-odds được thiết kế *sau khi* thấy kết quả của head affine (selection), và phép so sánh erasure bất đối xứng khiến "chỉ lớp Born xóa nhãn sạch" gần như hiển nhiên theo định nghĩa.

### Cited Findings
- NICE Qwen2.5-0.5B 5 fold (`reports/ext_c/v2/nice_Qwen2.5-0.5B_folds.csv`, 15 dòng = 3 head × 5 fold): Macro-F1 born 0.7150 (sd 0.069), born_logit **0.7474 (sd 0.017)**, linear **0.6747 (sd 0.066)**; Micro-F1 0.7532/0.7758/0.7275; Macro-AP 0.8066/0.8215/0.7653; LRAP 0.8780/0.8826/0.8585; ECE thô 0.1368/0.0580/0.0605; ECE Platt 0.0534/0.0568/0.0612; erase_target 0.1148/0.0930/0.4747; erase_other 0.0000/0.0000/0.0042; p_pos trước→sau 0.6958→0.1198 / 0.4939→0.0000 / 0.6547→0.4993; ERASER comp 0.1363/0.1176/0.1688, suff 0.1791/0.1973/0.1603 → khớp Table 7. Run "gốc" `nice_Qwen2.5-0.5B_folds.csv` (born, linear) trùng v2 đến 4 chữ số (xác nhận claim "re-running reproduced every number").
- Bayes (tính lại, ρ=0.2, ROPE 0.01, 5 fold): log-odds vs linear Macro-F1 P=0.879, AP 0.990, ECE thô P(ROPE)=0.883 và P(log-odds better)=0.09, ECE Platt 0.914/0.08, ERASER comp P(linear better)=0.993, suff 0.197 (khớp cột cuối Table 7); born vs linear F1 P=0.704, AP 0.901.
- 1.5B (3/5 fold; `qwen15/nice_Qwen2.5-1.5B_folds.csv`): F1 0.7209 vs 0.7336 (P linear better 0.54), AP 0.8195 vs 0.8008 (P=0.736), ECE 0.0551 vs 0.0494 (P_ROPE 0.695), erase 0.5161→0.0000 vs 0.6905→0.4989, side-effect 0 vs 0.0033 — khớp.
- ISO sub-char (3/5 fold, **4 epoch**; `iso_sub/…_folds.csv`): F1 0.6135 vs 0.5903 (P=0.60), AP 0.7102 vs 0.6715 (P=0.941), ECE 0.0197 vs 0.0337 (P=0.97), erase 0.4401→0 vs 0.7612→0.4994, side effect 0 vs 0.0055, comp 0.145 vs 0.244 — khớp.
- Metadata: `seed: 42`, `folds: 5`, `max_folds: 3` (1.5B, ISO), `epochs 8` (NICE)/`4` (ISO), lora_r 8, rank 4 — `*_metadata.json`. Setup trong bài (lr 2e-4, batch 8, pos_weight ≤20, max_len 96, hold-out 15% cho threshold/Platt) khớp `scripts/ext_c_train.py`.
- Self-explanation (Table 8; `reports/ext_c/selfexplain/summary_accepted_qwen2.5_3b.csv`): LLM n=40, comp 0.3997, suff 0.5730; random 0.2039/0.8511 → gain +0.196/+0.278; Born n=68, comp 0.2776, suff 0.3595; random 0.1266/0.6096 → gain +0.151/+0.250. Wilcoxon tính lại từ `detail_qwen2.5_3b.csv`: LLM comp gain p=0.064, suff p=6.0e-4; Born comp p=1.9e-6, suff p=8.9e-9 → khớp bảng. n=105 cặp; LLM có xác suất cho 101 cặp, chấp nhận (p≥0.5) 40 → khớp "40 of 101".

### Inferences
- **Chỉ 1 seed**: không có lặp seed; sd 0.017 vs 0.066 là sd giữa 5 fold của 1 lần train, không phải độ ổn định khi đổi seed. Câu "log-odds head is much more stable across folds" dựa trên 5 điểm; "Threats: Direction C uses 5 folds of one small dataset" đúng nhưng nên ghi rõ "single seed", "3 of 5 folds" cho 1.5B/ISO và epoch 4 cho ISO (bài có ghi trong text, không có trong caption Table 7).
- **Selection**: head log-odds (`BornLogitHead`) được thêm sau khi head affine thất bại về ECE và erasure (pilot report §2b: "chưa đạt"), rồi được chấm trên cùng folds; không có validation riêng cho lựa chọn thiết kế; không tune siêu tham số của linear head (lr/epoch dùng chung) nhưng head Born cũng không tune → công bằng ở mức "không ai tune", nhưng khởi tạo a=8,b=−2 (affine) và a=softplus⁻¹(1) (log-odds) là thiết kế thủ công.
- **Erasure bất đối xứng**: `BornHead.erase` đặt khối 4 tọa độ của nhãn j trong trạng thái ψ = 0 (trong head, sau khi W h đã chiếu) rồi tính lại xác suất không chuẩn hóa lại; `LinearHead.erase` chiếu hướng w_j khỏi h (trước head, đầu vào của mọi nhãn). Hai phép khác bản chất; "side effect = 0 của Born" là hệ quả cấu trúc của chính phép cắt khối (tương đương đặt logit_j = −∞ ở linear head, vốn cũng side-effect = 0). Với log-odds head, p_j sau erasure = σ(−13.8·softplus(a)+b) vì s bị clamp 1e-6 (logit(1e-6)=−13.8155) — "≈0" là do clamp + b không quá lớn, chứ không phải đảm bảo (nếu b > 13.8·softplus(a) thì p_j > 0.5). "Linear 0.65→0.50" ≈ σ(bias≈0) = 0.5: vì chiếu mất w_j nên logit chỉ còn bias. Hệ quả: "Born is the only layer that erases completely and in isolation" đúng với *phép erasure đã định nghĩa* nhưng baseline bị đặt ở thế bất lợi; không có baseline concept-erasure chuẩn (INLP/LEACE trên h, hoặc gate logit j).
- **Proposition 2**: chứng minh đúng (P_i(I−P_j)=P_i với i≠j do khối trực giao) nhưng tầm thường; áp dụng cho head (không renormalize → ψ sau erasure không còn là trạng thái đơn vị; nếu chuẩn hóa lại thì s_i đổi). Thông tin nhãn j vẫn còn trong h/LoRA và các khối khác (không đo leakage bằng probe). Không có unit test cho `born_head.py` (xem §7).
- Câu RQ4: "more accurate with the 0.5B backbone on both datasets" — trong dữ liệu: NICE F1 P=0.88, AP P=0.99; ISO F1 P=0.60, AP P=0.94: ISO chưa đạt tiêu chí 0.95 của chính bài; chỉ AP NICE đạt. Nên đổi thành "nominally better / AP credible only on NICE". 1.5B: linear tốt hơn về F1 (P 0.54), nên kết luận "small-model effect" là giả thuyết chưa kiểm (không có 1.5B full 5 fold, một seed).
- Table 8 không chứng minh "not more faithful": hai mô hình khác nhau, random baseline khác nhau (suff random 0.85 vs 0.61), n=40 vs 68, LLM comp gain p=0.064 (không đạt) nhưng text viết "Both kinds beat random by a similar margin". Chỉ là "no evidence of difference", không có test so sánh trực tiếp. Cũng: head Born/linear đã train **không được lưu** (bài ghi), nên so sánh "Born head vs LLM self-explanation" thực tế dùng projector Direction A (embedding Qwen), không phải Direction C.

### Gaps
- Không có checkpoint LoRA/head; ISO 3 fold, 1.5B 3 fold; không có log seed phụ.
- `reports/ext_c/*_log.txt` là log PowerShell (có progress bar), không có metric phụ ngoài CSV.

---

## 6. Proposition 1 và 2 (tests & toán)

### Takeaway
Cả hai mệnh đề đúng về toán, nhưng khá tầm thường và phạm vi hẹp hơn lời văn ("conference model is the special case"). Test chứng minh cho Prop 1 trên dữ liệu toy; Prop 2 không có test; 2/7 test cần torch không chạy được trong sandbox này.

### Cited Findings
- `tests/test_density_model.py::test_k1_reduces_to_fisat_projection`: DM(k=1, init="data", center=False, anchor=0, refine_epochs=0) so với `QuantumInspiredNFRClassifier._normalize_states/_learn_label_basis`, `assert_allclose(atol=1e-10)` — **PASS**. Điều kiện test = đúng các điều kiện của Prop 1 (k=1, β=0, không centering, centroid, không refinement).
- Chạy `PYTHONPATH=src python3 -m pytest tests`: **5 passed, 2 failed** (ModuleNotFoundError: torch ở `test_scores_are_probabilities_and_density_has_unit_trace` và `test_token_explanation_is_exact`, do `density_model._refine` import torch; torch không cài được trong sandbox — proxy chặn download.pytorch.org). Các test pass: k1 nesting, sequential-order-effect, correlated t-test, và 2 test của `test_metrics.py`/`test_statistical_reproducibility.py`. Không có test nào cho `src/quantum_re_nfr/born_head.py` hay `scripts/ext_b_*.py`.
- Phân rã token chính xác (§4.5) và erasure: kiểm bằng test torch-based (không chạy được ở đây) và bằng `erase_other_change=0.0000` trong CSV.

### Inferences
- Prop 1: ψ_conf = x/‖x‖; DM với β=0, không centering cho ψ = [x/‖x‖;0], v=[c;0] ⇒ ⟨v|ψ⟩² = cos²(x,c) ✓. Điều này chỉ nest điểm cos² của mô hình rank-1 gốc, **không** nest hybrid (TF-IDF + SVM) hay ma trận interference của mô hình hội nghị — vì vậy "conference model is the special case" (abstract) nên giới hạn thành "its projection score".
- Prop 2: đúng cho head trước khi sigmoid; câu "p_j = σ(−13.8 softplus(a)+b) ≈ 0" là suy ra từ clamp 1e-6; "≈0" cần điều kiện b nhỏ (đã nêu ở §5).

### Gaps
- Không chạy được 2 test torch → chưa xác nhận "numerical error < 1e-9" của phân rã token trong sandbox này (assert tolerance 1e-9 có trong test).
- `requirements-extension.txt` (torch 2.6.0, sentence-transformers 6.3.0, transformers 5.27.1, pandas 3.1.2, numpy 2.4.6) mâu thuẫn `requirements-lock.txt` (torch 2.12.1, sentence-transformers 5.6.0) — khác phiên bản giữa hai file; chưa có file lock chung cho extension.

---

## 7. Data leakage, threshold, fairness, nhất quán số–text

### Takeaway
Quy trình threshold đúng (inner 80/20 của training fold; test fold không dùng); cùng fold/seed cho mọi model; leakage NICE↔ISO được xử lý bằng khớp chuỗi chuẩn hóa. Còn thiếu: dedup nội bộ ISO, selection bias của biến thể/encoder, baseline untuned, không hiệu chỉnh đa so sánh.

### Cited Findings
- Threshold (`scripts/ext_a_run.py`): `inner_split` 80/20 của `tr`, `best_threshold` trên `iva` rồi áp lên `te` (grid 0.05–0.95); fold chung cho mọi model (`repeated_folds` một lần/ repeat-fold) → đúng claim "Thresholds tuned on inner splits… every model shares folds".
- "At least one label" rule (`decide`) áp dụng cho mọi model — đúng.
- Few-shot: ngưỡng 0.5 cố định, không inner split — đúng như bài.
- Số "28 texts" và "4,113/4,144, 38.4%/10.6% multi-label": n khớp metadata; tỷ lệ đa nhãn và 28 không kiểm được (thiếu data).
- Pilot bản đầu (`reports/ext_a/pilot/`, 3 repeat/2×5-fold) khác bản đầy đủ: projector few-shot n≤2 0.455 (3 repeat) vs 0.472 (10 repeat) — đã thay trong bài bằng bản đầy đủ; không thấy trộn pilot vào bảng.
- Không thấy số trong bài mâu thuẫn với CSV; chênh làm tròn: Qwen-mean projector n≤2 0.484 (bài) vs 0.483 (pilot doc) — cùng giá trị 0.4835.
- Text nội bộ: Table 1 "dm_k3_iso vs LR on ISO sub-char P(ROPE)=0.83", "K=3 vs 1 P(ROPE) 0.43–0.67", "k=5 P(ROPE) 0.63–1.00" — các giá trị nằm trong `*_bayes.csv`/`extra`; ví dụ `extra/…_bayes.csv` cho k5 vs k3: P_rope 0.9974 (NICE ISO) — phù hợp khoảng 0.63–1.00. Không phát hiện mâu thuẫn số.

### Inferences
- **Selection bias** (đã nêu §2): projector và Qwen-mean được chọn là "main" sau khi xem NICE; PROMISE_exp projector *thua* LR với Qwen (−0.029, P=0.85) nên dữ liệu thật không củng cố "projector tốt nhất" ngoài NICE/ISO. Bài trình bày trung thực nhưng bảng "bold best" cổ vũ đọc lướt.
- **Số siêu tham số**: đề xuất ≥ 9 biến thể + 6 giá trị λ/frozen (Table 4) khám phá trên cùng dữ liệu; baseline 3 mô hình × siêu tham số mặc định. Không có tuning nested cho baseline.
- **So sánh nhiều lần**: không hiệu chỉnh; P(better) 0.95 là ngưỡng cho từng cặp đơn lẻ.
- **Các tuyên bố "claim vs result" cần chỉnh**: (a) "credibly beats the conference model on all three datasets" — ISO sub-char P=0.95 (đúng ngưỡng), ISO char: gain ~0.008–0.014 (ngang TF-IDF, bài nói rõ "all models within 0.015"); (b) abstract "density-matrix model clearly beats the conference model" nên ghi "TF-IDF hybrid"; (c) RQ4/Abstract "at least as well calibrated" — ECE raw tương đương nhưng không giảm overconfidence (bài đã ghi).

### Gaps
- Không thể chạy lại bất kỳ thí nghiệm nào (thiếu dữ liệu thô, GPU/torch/Ollama). Mọi xác nhận = tính lại từ CSV kết quả đã lưu.

---

## 8. Data/code availability, AI declaration, tái lập

### Takeaway
Các tuyên bố availability phần lớn đúng; có 3 khoảng trống tái lập đáng kể.

### Cited Findings
- Có trong repo: `scripts/ext_a_run.py`, `ext_a_eraser.py`, `ext_a_hierarchical.py`, `ext_a_subsense_*.py`, `ext_b_make_items.py`, `ext_b_llm_survey.py`, `ext_b_analysis.py`, `ext_b_itemfit.py`, `ext_b_mixed.py`, `ext_c_train.py`, `ext_c_selfexplain.py`, `src/quantum_re_nfr/{density_model,born_head,iso25010,stats,encoders,datasets}.py`, per-fold CSV (`reports/ext_*`), 50,400 LLM responses, items & forms (`experiments/direction_b/*.csv`) — khớp "Code, configuration, per-fold results and the Direction B materials … are in the repository".
- Dữ liệu NICE/ISO không lưu trong repo (`data/raw/.gitkeep`), NICE tải bằng `scripts/download_datasets.py` (có SHA-256), ISO tải tay theo `data/README.md` (zip SHA-256 `a16a4f…8a83e`) — khớp câu "NICE is downloaded by the provided script; the ISO corpus is obtained from Mendeley". Dữ liệu `data/cv/promise_exp_10fold/` có trong repo (cho bài hội nghị).
- Tuyên bố AI: pilot report/paper ghi dùng AI hỗ trợ code, phân tích, viết; "authors verified all results". Repo có `docs/phan_hoi_muc_4_khai_bao_ai.docx` (khai báo AI cho bài hội nghị). Không có bằng chứng mâu thuẫn; nhưng pilot report được viết bằng giọng "mình"/AI-assisted — bài nên cho biết model/công cụ AI cụ thể nếu tạp chí yêu cầu.

### Inferences
- Không có entry point "một lệnh" tái lập ext_*: `ARTIFACT_README.md` và README gốc chỉ mô tả pipeline FISAT; lệnh ext_* chỉ có rải rác trong `docs/journal_extension_pilot_report.md` và docstring; thiếu `Makefile`/script `run_ext_all` và thiếu danh mục "bảng → script → file kết quả".
- Mâu thuẫn requirements (extension vs lock) và Windows/CUDA-only (đường dẫn `D:\...` trong metadata `out`) làm giảm khả năng tái lập.
- Ollama: không ghi digest model; truncation 8 token (xem §4).
- `paper/journal/README.md` nói bản thảo chưa biên dịch trên máy dev ("chưa biên dịch thử"); PDF của người dùng đã biên dịch (không kiểm trong tài liệu này).

### Gaps
- Không kiểm được hình `fig_subsense_reg.pdf` sinh ra từ code nào (script `ext_a_subsense_figure.py` có, nhưng không chạy).

---

## 9. Danh mục 8+ số tính lại độc lập (đối chiếu bài)

| # | Claim bài | Tính lại từ file thô | Kết quả |
|---|---|---|---|
| 1 | NICE mpnet projector 0.692 / LR 0.689 | mean macro_f1 100 fold | 0.692 / 0.689 ✓ |
| 2 | PROMISE Qwen-mean projector 0.692 vs LR 0.722 | 100 fold | 0.692 / 0.722 ✓ |
| 3 | ISO sub 0.601 / char 0.777 (30 fold) | mean | 0.601 / 0.777 ✓ |
| 4 | fisat_hybrid_tfidf NICE 0.618 | mean | 0.6178 ✓ |
| 5 | few-shot n≤2 0.472/0.484/0.487 | 10 repeat mean | ✓ (0.4835 làm tròn 0.484) |
| 6 | SetFit n≤2 0.412 | | 0.412 ✓ |
| 7 | Δ_A −0.115, q 0.012 | pivot AB/BA từ llm_responses.csv | −0.1152, +0.0117 ✓ |
| 8 | 50,400 responses, 568 parse fail | len, isna | 50,400, 568 ✓ |
| 9 | Conjunction 72.2% | 6,868 bộ ba | 72.19% ✓ |
| 10 | BIC 25/10; item-level 31/3/1 | idxmin theo (group,pair) | 25/10; 31/3/1 ✓ |
| 11 | Born log-odds 0.747±0.017 vs linear 0.675±0.066 | 5 fold sd | 0.7474 (0.017) / 0.6747 (0.066) ✓ |
| 12 | 1.5B 0.721 vs 0.734 | 3 fold | 0.7209 / 0.7336 ✓ |
| 13 | ISO ARI 0.011/0.109/0.258 | mean 3 seed | 0.011/0.109/0.258 ✓ |
| 14 | Self-explain n=40/68 | summary_accepted | 40/68 ✓, gains khớp |

## 10. Đề xuất cải thiện (ưu tiên theo mức ảnh hưởng đến độ tin cậy Q3)

1. Ghi rõ & giảm selection bias: tách một holdout (vd chọn biến thể/encoder trên PROMISE_exp/ISO, báo cáo trên NICE hoặc ngược lại) hoặc nested CV; chuẩn hóa "mô hình chính" trước khi chạy 10×10; thêm hiệu chỉnh đa so sánh (Holm/FDR hoặc báo cáo số cặp).
2. Tune baseline ngang sức (grid C cho LR/SVM, nhiều iteration/epoch cho SetFit; baseline "LR/SVM + mô tả ISO làm mẫu bổ sung" và zero-shot nearest-description) để tách tác dụng tri thức ISO khỏi dạng projector.
3. Direction B: tăng `num_predict`, audit parse, lặp lại với tập item cân bằng thật (≥8 item hai nhãn/cặp hoặc bổ sung câu tự viết), thêm mô hình lượng tử đủ linh hoạt (chiều ≥3/phức, projector theo item) và đưa script + log mô phỏng recoverability vào repo (hiện chỉ có con số trong pilot doc); ghi digest Ollama; thêm CI cluster theo item.
4. Direction C: ≥3 seed, đủ 5 fold cho 1.5B/ISO, cùng số epoch; thêm baseline erasure chuẩn (LEACE/INLP trên h, hoặc cổng logit) và probe rò rỉ nhãn sau erasure; đổi câu "more accurate on both datasets" theo P thực (ISO F1 0.60).
5. Tái lập: một script/Makefile chạy `ext_*` theo thứ tự, bảng ánh xạ Table→file, đồng bộ `requirements-extension.txt` với lock, lưu checkpoint/seed; script tải ISO tự động hoặc hướng dẫn rõ; test cho `born_head.py` (nesting/erasure) và `ext_b_analysis`.
6. Văn bản: sửa "8 carrying both labels" thành số thực (6/4/6/5/8), "ARI close to random" → "collapsed (ARI=0 by degeneracy)", giới hạn "conference model is the special case" thành "its projection score", cập nhật comment header (v0.1→v0.3).
