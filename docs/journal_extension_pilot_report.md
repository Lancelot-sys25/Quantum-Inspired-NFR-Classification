# Bản mở rộng tạp chí – Báo cáo chạy thử (12/2026)

Theo đề xuất `de_xuat_mo_rong_journal.pdf`, mốc tháng 12/2026 là: chạy thử Hướng A, B; chốt dữ liệu.
Báo cáo này ghi lại những gì đã làm, kết quả chạy thử và những việc còn lại.
**Mục "chạy thử" dùng cỡ mẫu nhỏ; các mục "bản đầy đủ", "Qwen", "ISO 25010", "ERASER", "Hướng C" và "6 LLM" là kết quả chạy đầy đủ.**

## 0. Môi trường (toàn bộ trên ổ D)

| Thành phần | Vị trí |
|---|---|
| Python 3.11.9 | `D:\tools\Python311` |
| venv của dự án | `D:\nckh\Quantum-Inspired-NFR-Classification\.venv` (torch 2.6 + CUDA 12.4, sentence-transformers, setfit, peft) |
| Cache pip / Hugging Face / embedding | `D:\nckh\.cache\{pip,hf,embeddings}` |
| Ollama + model | `D:\tools\Ollama`, model ở `D:\tools\ollama-models` (biến môi trường `OLLAMA_MODELS`) |
| Dữ liệu | `data/raw/` (NICE, PROMISE_exp – đã kiểm SHA-256) |

Mỗi lần mở PowerShell mới để chạy script:

```powershell
cd D:\nckh\Quantum-Inspired-NFR-Classification
.\.venv\Scripts\Activate.ps1
$env:HF_HOME="D:\nckh\.cache\hf"; $env:PYTHONPATH="scripts"
```

## 1. Hướng A – Nhãn density-matrix trên embedding LLM

### Mã nguồn mới

| Tệp | Vai trò |
|---|---|
| `src/quantum_re_nfr/density_model.py` | `DensityMatrixLabelClassifier`: mỗi nhãn là ρ_j = Σ_m w_jm \|v_jm⟩⟨v_jm\| (k nghĩa con); điểm Born s_j = ⟨ψ\|ρ_j\|ψ⟩; ma trận interference hình học Tr(ρ_iρ_j); phép đo tuần tự ‖P_b P_a ψ‖² (nối sang Hướng B); giải thích theo token **chính xác** (tổng đóng góp = điểm) |
| `src/quantum_re_nfr/iso25010.py` | Mô tả (tự diễn đạt, không trích nguyên văn) các đặc tính con ISO/IEC 25010 → khởi tạo k nghĩa con của mỗi nhãn |
| `src/quantum_re_nfr/encoders.py` | Encoder `st:` (sentence-transformers) và `mean:` (mean-pooling LLM bất kỳ, ví dụ Qwen) + cache |
| `src/quantum_re_nfr/datasets.py` | Nạp NICE, PROMISE_exp thống nhất |
| `src/quantum_re_nfr/stats.py` | Bayesian correlated t-test (Benavoli et al. 2017) + corrected resampled t-test |
| `scripts/ext_a_run.py` | Thí nghiệm: `--protocol full` (R×K CV, iterative stratification) và `--protocol fewshot` (≤ n mẫu/nhãn) |
| `tests/test_density_model.py` | Kiểm chứng: **k = 1 trùng đúng mô hình FISAT**, vết ρ = 1, giải thích chính xác, có hiệu ứng thứ tự |

Hai điểm kỹ thuật cần viết vào bài:

1. **Trạng thái được căn giữa và thêm "anchor"**: ψ = [z/‖z‖, β]/√(1+β²). Không có anchor thì quy tắc Born không phân biệt dấu (câu *ngược* nhãn Security cũng có điểm cao như câu *đúng* Security). Anchor phá đối xứng này mà mô hình vẫn là phép chiếu thuần túy.
2. **Giải thích chính xác**: vì mean-pooling tuyến tính theo vector token, biên độ ⟨v|ψ⟩ tách đúng thành tổng theo token, nên tổng đóng góp token + hạng anchor = s_j (sai số 1e-9 trong test).

### Chạy thử 1: NICE, 2×5-fold, encoder all-mpnet-base-v2

Lệnh: `python scripts/ext_a_run.py --dataset nice --protocol full --repeats 2 --folds 5 --out reports/ext_a/pilot`

| Mô hình | Macro-F1 | Micro-F1 | LRAP | Macro-AP |
|---|---|---|---|---|
| dm_k3_iso_projector | **0.702** ± 0.059 | **0.746** | **0.874** | **0.777** |
| dm_k5_iso | 0.684 ± 0.049 | 0.730 | 0.855 | 0.759 |
| dm_k3_data (không ISO) | 0.683 ± 0.052 | 0.731 | 0.855 | 0.759 |
| dm_k3_iso | 0.680 ± 0.048 | 0.727 | 0.856 | 0.761 |
| emb_svm | 0.680 ± 0.047 | 0.727 | 0.861 | 0.762 |
| emb_logreg | 0.679 ± 0.043 | 0.709 | 0.863 | 0.764 |
| dm_k1_iso | 0.677 ± 0.049 | 0.721 | 0.860 | 0.762 |
| dm_k3_iso_closedform (không tinh chỉnh) | 0.645 ± 0.067 | 0.671 | 0.845 | 0.720 |
| tfidf_svm (baseline cũ) | 0.631 ± 0.054 | 0.698 | 0.826 | 0.717 |
| fisat_hybrid_tfidf (mô hình FISAT) | 0.619 ± 0.058 | 0.685 | 0.822 | 0.717 |
| dm_k1_fisat (= mô hình FISAT trên embedding mới) | 0.590 ± 0.040 | 0.615 | 0.797 | 0.515 |
| fisat_contrastive_tfidf | 0.455 ± 0.068 | 0.495 | 0.693 | 0.682 |

Bayesian correlated t-test (ROPE = 0.01 Macro-F1), dm_k3_iso so với:

| Đối thủ | Chênh lệch | P(dm tốt hơn) | P(tương đương) | P(đối thủ tốt hơn) |
|---|---|---|---|---|
| dm_k1_fisat | +0.090 | **1.00** | 0.00 | 0.00 |
| fisat_hybrid_tfidf | +0.061 | 0.91 | 0.06 | 0.04 |
| tfidf_svm | +0.050 | 0.87 | 0.08 | 0.05 |
| dm_k1_iso | +0.004 | 0.31 | 0.55 | 0.15 |
| emb_logreg | +0.001 | 0.35 | 0.34 | 0.31 |

Với biến thể projector (dm_k3_iso_projector) làm mốc: so với tfidf_svm +0.071 (P = 0.99), fisat_hybrid +0.082 (P = 0.99), emb_logreg +0.023 (P = 0.70), dm_k1_iso +0.025 (P = 0.69); file `nice_full_*_bayes_projector.csv`.

**Đọc kết quả (trung thực):**

* Chuyển từ TF-IDF sang embedding + density matrix tăng rõ (+0.06–0.09 Macro-F1 so với mô hình FISAT). Đây là cải thiện lớn đầu tiên so với bài gốc.
* Trên **toàn bộ dữ liệu**, density matrix **ngang** logistic regression/SVM trên cùng embedding – chưa thắng. Đúng như đề xuất dự kiến: lợi thế cần chứng minh nằm ở **few-shot** (mục dưới) và ở **giải thích + hình học nhãn**, không phải ở full-data.
* k > 1 so với k = 1: chênh lệch nhỏ, chưa có ý nghĩa ở 10 fold. Biến thể **projector** (rank-k) đang tốt nhất (+0.02) → nên đưa projector thành mô hình chính và chạy 10×10 để xác nhận.
* Tinh chỉnh bằng gradient quan trọng (closed-form kém 0.035).

### Chạy thử 2: few-shot (≤ 2/5/10 mẫu mỗi nhãn) có SetFit

Lệnh: `python scripts/ext_a_run.py --dataset nice --protocol fewshot --shots 2 5 10 --repeats 3 --setfit ...` (ngưỡng cố định 0.5, phần còn lại của NICE làm test). Macro-F1 trung bình 3 lần lặp:

| Mô hình | ≤ 2 mẫu/nhãn | ≤ 5 | ≤ 10 |
|---|---|---|---|
| dm_k3_iso_projector | **0.455** | 0.521 | **0.591** |
| dm_k1_iso | 0.383 | 0.535 | 0.584 |
| dm_k3_iso | 0.381 | 0.529 | 0.576 |
| dm_k3_data (không ISO) | 0.344 | 0.510 | 0.572 |
| SetFit (paraphrase-mpnet) | 0.389 | **0.552** | 0.549 |
| emb_svm | 0.346 | 0.504 | 0.576 |
| emb_logreg | 0.336 | 0.508 | 0.560 |
| dm_k1_fisat | 0.349 | 0.463 | 0.470 |
| tfidf_svm | 0.238 | 0.367 | 0.446 |

**Đọc kết quả:**

* Đây là nơi giả thuyết của Hướng A có tín hiệu: ở ≤ 2 mẫu/nhãn projector rank-3 khởi tạo từ ISO hơn SetFit +0.065 và hơn LR trên embedding +0.12; ở ≤ 10 mẫu hơn SetFit +0.04.
* Khởi tạo ISO có ích khi rất ít dữ liệu: dm_k3_iso so với dm_k3_data là +0.037 ở 2 mẫu, gần như bằng 0 ở 10 mẫu – đúng kỳ vọng (tri thức tiên nghiệm quan trọng nhất khi ít dữ liệu).
* **Chưa đủ chứng minh**: chỉ 3 lần lặp, nên Bayesian test (đã hiệu chỉnh Nadeau–Bengio cho các lần chia lặp lại) cho xác suất "tốt hơn" chỉ 0.55–0.80 so với SetFit/LR; chỉ thắng tfidf_svm rõ ràng (0.91–0.94). Ở ≤ 5 mẫu SetFit đang dẫn. Bản đầy đủ cần ≥ 10 lần lặp và báo cáo cả LRAP/Macro-AP (không phụ thuộc ngưỡng).
* Đề xuất viết "thắng SVM, SetFit khi ≤ 10 mẫu mỗi nhãn": hiện mới thấy ở 2 và 10 mẫu, chưa ở 5 mẫu – cần chạy đủ trước khi khẳng định.

_Lưu ý về kiểm định_: trong lúc làm, mình đã sửa một lỗi trong `stats.py` (hệ số hiệu chỉnh bị tính thành n_test/(n_train − n_test) thay vì n_test/n_train); mọi bảng Bayes ở đây đã được tính lại sau khi sửa.

### Bản đầy đủ (13/12/2026): 10×10-fold + few-shot 10 lần lặp

Encoder all-mpnet-base-v2; kết quả trong `reports/ext_a/full/`. Kiểm định: Bayesian correlated t-test, ROPE = 0.01 Macro-F1, hiệu chỉnh Nadeau–Bengio.

**10×10-fold (100 fold), Macro-F1:**

| Mô hình | NICE (đa nhãn) | PROMISE_exp (đơn nhãn) |
|---|---|---|
| dm_k3_iso_projector | **0.692** | 0.676 |
| emb_logreg | 0.689 | 0.689 |
| emb_svm | 0.684 | **0.692** |
| dm_k1_iso | 0.683 | 0.686 |
| dm_k3_iso | 0.681 | 0.685 |
| dm_k5_iso | 0.680 | 0.683 |
| dm_k3_iso_closedform | 0.651 | 0.649 |
| tfidf_svm | 0.618 | 0.634 |
| fisat_hybrid_tfidf (bài FISAT) | 0.618 | 0.621 |
| dm_k1_fisat | 0.576 | 0.581 |

* dm_k3_iso hơn mô hình FISAT: NICE +0.063 (P(tốt hơn) = 0.98, p = 0.02); PROMISE_exp +0.064 (P = 0.95, p = 0.047). **Đây là cải thiện có ý nghĩa thống kê, trên cả 2 bộ.**
* So với LR/SVM trên cùng embedding và giữa k = 1/3/5: **tương đương** (|chênh lệch| ≤ 0.016, không có kết luận nào có P > 0.6). Projector dẫn đầu ở NICE nhưng thua nhẹ ở PROMISE_exp.

**Few-shot, 10 lần lặp, Macro-F1 (Macro-AP trong ngoặc):**

| Mô hình | ≤ 2 mẫu/nhãn | ≤ 5 | ≤ 10 |
|---|---|---|---|
| dm_k3_iso_projector | **0.472** (**0.535**) | 0.528 (0.602) | **0.580** (0.644) |
| SetFit | 0.412 (0.492) | **0.543** (**0.623**) | 0.576 (**0.669**) |
| dm_k1_iso | 0.402 (0.477) | 0.533 (0.587) | 0.571 (0.632) |
| dm_k3_iso | 0.403 (0.477) | 0.529 (0.581) | 0.569 (0.628) |
| emb_svm | 0.363 (0.435) | 0.509 (0.566) | 0.569 (0.621) |
| emb_logreg | 0.356 (0.432) | 0.510 (0.567) | 0.563 (0.620) |
| dm_k3_data (không ISO) | 0.359 (0.436) | 0.513 (0.567) | 0.564 (0.621) |
| tfidf_svm | 0.239 (0.290) | 0.377 (0.435) | 0.453 (0.525) |
| fisat_hybrid_tfidf | 0.244 (0.289) | 0.376 (0.433) | 0.449 (0.524) |

Projector so với (chênh Macro-F1; P(tốt hơn)):

| | ≤ 2 | ≤ 5 | ≤ 10 |
|---|---|---|---|
| SetFit | +0.060; 0.57 | −0.015; 0.39 | +0.004; 0.47 |
| emb_logreg | +0.116; 0.76 | +0.019; 0.60 | +0.017; 0.56 |
| dm_k3_data (bỏ ISO) | +0.113; 0.72 | +0.015; 0.56 | +0.016; 0.55 |
| tfidf_svm | +0.233; 0.84 | +0.151; 0.95 | +0.127; **0.97** |

**Kết luận trung thực cho Hướng A:**

1. **Đã chứng minh được**: mô hình mới vượt rõ mô hình FISAT và TF-IDF (full-data trên 2 bộ, few-shot 5–10 mẫu).
2. **Có xu hướng nhưng chưa chắc chắn**: ở mức ≤ 2 mẫu/nhãn, projector + khởi tạo ISO cao nhất (+0.06 so với SetFit, +0.12 so với LR, +0.11 so với bản không dùng ISO), và lợi thế này giảm dần khi có nhiều dữ liệu hơn – đúng như kỳ vọng về vai trò của tri thức ISO. Nhưng phương sai giữa các lần lặp lớn, và hiệu chỉnh Nadeau–Bengio rất bảo thủ khi tập test chiếm ~95%, nên P chỉ 0.57–0.76.
3. **Không đúng như đề xuất**: "thắng SetFit khi ≤ 10 mẫu mỗi nhãn" – ở 5 và 10 mẫu là **ngang SetFit** (SetFit có Macro-AP cao hơn). k > 1 không tốt hơn k = 1 ở full-data.
4. Gợi ý viết bài: đặt đóng góp chính của Hướng A là **"độ chính xác ngang mô hình mạnh nhất + giải thích chính xác theo token + hình học nhãn dùng được cho Hướng B/C"**, và kết quả few-shot ở ≤ 2 mẫu là ưu điểm phụ. Để củng cố điểm 2: tăng lên 30 lần lặp và thêm bộ dữ liệu thứ 2; thử encoder LLM (`mean:Qwen/Qwen3-Embedding-0.6B`).

### Encoder LLM: Qwen3-Embedding-0.6B (13/12/2026)

Hai cách gộp vector: `mean:` (trung bình token – giữ được giải thích chính xác) và `st:` (token cuối, cách gốc của Qwen). Cùng các lần chia dữ liệu như mpnet (SetFit dùng lại kết quả cũ vì few-shot chia giống hệt). File: `reports/ext_a/full/*Qwen3*`, kiểm định: `qwen_bayes_comparisons.csv`.

**10×10-fold, Macro-F1:**

| Mô hình | NICE mpnet | NICE Qwen-mean | NICE Qwen-st | PROMISE mpnet | PROMISE Qwen-mean | PROMISE Qwen-st |
|---|---|---|---|---|---|---|
| dm_k3_iso_projector | 0.692 | **0.700** | 0.691 | 0.676 | 0.692 | 0.689 |
| dm_k3_iso | 0.681 | 0.695 | 0.690 | 0.685 | 0.707 | 0.696 |
| dm_k1_iso | 0.683 | 0.689 | 0.690 | 0.686 | 0.702 | 0.703 |
| emb_logreg | 0.689 | 0.690 | 0.689 | 0.689 | **0.722** | 0.715 |
| emb_svm | 0.684 | 0.673 | **0.696** | 0.692 | 0.705 | 0.712 |

**Few-shot NICE, Macro-F1 (≤ 2 / 5 / 10 mẫu mỗi nhãn):**

| Mô hình | mpnet | Qwen-mean | Qwen-st |
|---|---|---|---|
| dm_k3_iso_projector | 0.472 / 0.528 / 0.580 | 0.483 / 0.537 / 0.577 | **0.487** / 0.542 / 0.580 |
| dm_k1_iso | 0.402 / 0.533 / 0.571 | 0.426 / 0.533 / 0.576 | 0.421 / 0.536 / 0.575 |
| emb_logreg | 0.356 / 0.510 / 0.563 | 0.398 / 0.512 / 0.570 | 0.379 / 0.521 / **0.583** |
| SetFit (mpnet) | 0.412 / **0.543** / 0.576 | | |

**Kết luận sau khi có 3 encoder:**

1. **Kết quả nhất quán nhất**: ở ≤ 2 mẫu/nhãn, projector rank-3 khởi tạo ISO đứng đầu với **cả 3 encoder** (+0.06 → +0.075 so với SetFit, +0.085 → +0.12 so với LR, +0.06 → +0.07 so với k = 1). Mỗi lần so riêng P(tốt hơn) chỉ 0.6–0.8, nhưng việc lặp lại cùng chiều trên 3 encoder là bằng chứng đáng kể – nên gộp lại bằng kiểm định phân cấp (Bayesian hierarchical test, Benavoli et al. 2017) trong bài.
2. **Kết quả bất lợi, cần viết thẳng**: trên PROMISE_exp (đơn nhãn) với Qwen, LR **tốt hơn** projector −0.027 đến −0.029 (P(LR tốt hơn) = 0.77–0.85). Nghĩa là density matrix có lợi cho đa nhãn và ít dữ liệu, không phải mọi tình huống.
3. k = 3 so với k = 1 ở full-data: vẫn tương đương với cả 3 encoder (P(tương đương) 0.43–0.67). Lợi ích của nhiều nghĩa con chỉ xuất hiện ở few-shot ≤ 2 mẫu.
4. Đổi encoder sang LLM giúp mọi mô hình (+0.01 → +0.03 trên PROMISE_exp) nhưng **không đổi thứ hạng** – kết luận ở trên không phụ thuộc encoder.
5. Gợi ý: dùng **Qwen-mean làm encoder chính** trong bài (tốt nhất trên NICE, và là cách duy nhất cho giải thích token chính xác); mpnet và Qwen-st để ở mục độ bền (robustness).

### Bộ dữ liệu thứ hai: ISO/IEC 25010 hierarchical (13/12/2026)

Mendeley Data doi:10.17632/2k7fkxxwbt.1 (CC BY 4.0), đã bỏ nguồn PROMISE và 28 câu trùng NICE (xem `data/README.md`). Encoder mpnet. Do bộ lớn gấp ~10 lần NICE, CV dùng **3×10-fold** (mỗi fold test ~410 câu); few-shot 10 lần lặp.

**3×10-fold, Macro-F1:**

| Mô hình | 27 đặc tính con (38 % đa nhãn) | 7 đặc tính (10.6 % đa nhãn) |
|---|---|---|
| dm_k3_iso_projector | **0.601** | **0.777** |
| emb_logreg | 0.597 | 0.769 |
| emb_svm | 0.596 | 0.775 |
| dm_k3_iso | 0.591 | 0.771 |
| dm_k1_iso | 0.586 | 0.763 |
| tfidf_svm | 0.569 | 0.766 |
| fisat_hybrid_tfidf (bài FISAT) | 0.559 | 0.763 |

* Đặc tính con: dm_k3_iso hơn mô hình FISAT +0.032 (P = 0.95); so với LR thì **tương đương thực tế** (P(ROPE) = 0.83); projector so với LR: P(ROPE) = 0.76.
* Đặc tính (7 nhãn, ít đa nhãn, nhiều dữ liệu): mọi mô hình gần như bằng nhau (kể cả TF-IDF) – khi dữ liệu nhiều, lợi thế biểu diễn biến mất.

**Few-shot (27 đặc tính con), Macro-F1:**

| Mô hình | ≤ 2 mẫu/nhãn | ≤ 5 | ≤ 10 |
|---|---|---|---|
| dm_k3_iso_projector | **0.343** | 0.371 | 0.428 |
| dm_k1_iso | 0.307 | **0.390** | 0.444 |
| emb_logreg | 0.273 | 0.387 | **0.445** |
| dm_k3_data (không ISO) | 0.272 | 0.365 | 0.430 |
| tfidf_svm / fisat_hybrid | 0.117 | 0.178 | 0.239 |

Projector so với LR ở ≤ 2 mẫu: +0.070 (P = 0.71); so với bản không ISO: +0.071 (P = 0.74).

**Kết luận gộp Hướng A (2 bộ dữ liệu × 3 encoder):** mẫu hình lặp lại ở mọi cấu hình – (1) mô hình mới vượt rõ mô hình FISAT; (2) khi đủ dữ liệu, ngang LR/SVM trên cùng embedding; (3) ở ≤ 2 mẫu/nhãn, projector khởi tạo ISO dẫn đầu +0.06 → +0.12, và phần lớn lợi thế đến từ **tri thức ISO** (so với cùng mô hình không ISO). Đây nên là thông điệp chính của Hướng A trong bài.

### ERASER: độ trung thực của giải thích token (13/12/2026)

`scripts/ext_a_eraser.py`, NICE, Qwen-mean (CPU), 3 lần chia 80/20, 315 cặp (requirement, nhãn đúng). Xóa / giữ top 5–50 % token rồi **mã hóa lại câu** bằng LLM; AOPC trung bình. Kết quả: `reports/ext_a/eraser/`.

| Mô hình | Cách giải thích | Comprehensiveness ↑ | Sufficiency ↓ |
|---|---|---|---|
| dm_k3_iso_projector | nội tại (phân rã Born, chính xác) | 0.224 | 0.233 |
| | occlusion (hậu kỳ, tốn T lần mã hóa) | **0.336** | **0.195** |
| | ngẫu nhiên | 0.101 | 0.441 |
| dm_k3_iso (density) | nội tại | 0.219 | **0.172** |
| | ngẫu nhiên | 0.081 | 0.396 |
| emb_logreg | nội tại tuyến tính (w·h_t/T, cũng chính xác) | **0.293** | 0.185 |
| | ngẫu nhiên | 0.111 | 0.461 |

**Đọc kết quả (trung thực):**

* Giải thích nội tại của density matrix **tốt hơn ngẫu nhiên rất rõ** (comprehensiveness +0.12 → +0.14, sufficiency −0.21 → −0.22; Wilcoxon p < 1e-40) – không cần LIME/SHAP.
* Nhưng: (a) occlusion hậu kỳ trung thực hơn phân rã nội tại (+0.11 comprehensiveness); (b) LR trên cùng embedding cũng có phân rã token *chính xác* (vì tuyến tính) và đạt comprehensiveness cao hơn. Vì vậy **không nên viết "giải thích chính xác" là ưu điểm riêng của mô hình lượng tử** – mọi mô hình tuyến tính theo mean-pooling đều có. Điểm riêng của mô hình lượng tử là phân rã theo **từng nghĩa con** (biết token nào kích hoạt nghĩa "confidentiality" hay "authenticity" của Security) và ma trận interference giữa nhãn.
* Lý do phân rã "chính xác" vẫn không hoàn toàn trung thực theo ERASER: phân rã đúng tuyệt đối cho **vector token đã ngữ cảnh hóa**, còn ERASER xóa token rồi chạy lại LLM nên ngữ cảnh của các token khác cũng đổi.

## 2. Hướng B – Kiểm chứng tính "lượng tử" của việc gán nhãn

### Đã chuẩn bị

* `experiments/direction_b/items.csv`: 120 requirement, 5 cặp nhãn (security|usability, performance|scalability, availability|fault_tolerance, usability|look_and_feel, operability|maintainability).
* 3 phiếu Latin square (`form_1..3.csv`), 3 điều kiện AB / BA / CONJ – xem `experiments/direction_b/README.md`.
* `scripts/ext_b_llm_survey.py` (hỏi LLM qua Ollama, hội thoại nhiều lượt), `scripts/ext_b_analysis.py` (order effect + bootstrap theo người, kiểm định QQ, so sánh classical/quantum 2-D/saturated bằng AIC/BIC, ngụy biện kết hợp).

**Lưu ý dữ liệu:** NICE có ít câu mang **cả hai** nhãn cho vài cặp (operability|maintainability chỉ có 4, security|usability 5), nên script đã bù bằng câu một nhãn. ~150 requirement tự viết trong đề xuất nên ưu tiên viết câu "hai nhãn" cho các cặp này.

### Chạy thử với 2 LLM (qwen2.5:3b, llama3.2:3b; 30 câu × 3 lần lấy mẫu)

* **Hiệu ứng thứ tự rõ**: khi một nhãn được hỏi *sau*, LLM nói "Yes" nhiều hơn. Gộp tất cả: P(Yes A | A hỏi trước) − P(Yes A | A hỏi sau) = −0.27 (CI bootstrap 95% [−0.36, −0.21]).
* **Ngụy biện kết hợp mạnh**: điểm "cả A và B" > min(điểm A, điểm B) ở 60% câu trả lời (llama3.2: 87%, qwen2.5: 33%), trung bình vượt 24 điểm, Wilcoxon p < 0.001 → vi phạm xác suất cổ điển.
* **QQ equality**: gộp chung q = 0.078 (CI [0.03, 0.13]) – lệch khỏi 0, tức mô hình lượng tử 2-D đơn giản **cũng không khớp hoàn toàn**; theo AIC, quantum 2-D thắng classical ở vài cặp (security|usability, operability|maintainability) nhưng thua ở các cặp khác.
* Kết luận chạy thử: có vi phạm xác suất cổ điển ở LLM (đủ để viết), nhưng mô hình lượng tử tối giản chưa giải thích hết. Đây chính là kết quả "trung thực, công bố được" mà đề xuất đã tính đến.

### Bản đầy đủ với 6 LLM (13/12/2026)

qwen2.5:3b, llama3.2:3b, phi4-mini, gemma3:4b, mistral:7b, qwen2.5:7b (Ollama) × 120 câu × 3 điều kiện × 10 lần lấy mẫu (nhiệt độ 0.7) = 50 400 câu trả lời; 568 câu không đọc được (gần hết là điểm 0–100 của mistral và phi4-mini ở điều kiện CONJ) bị bỏ. File: `experiments/direction_b/llm_responses.csv`, `reports/ext_b/`.

**Hiệu ứng thứ tự và QQ** (gộp 5 cặp nhãn; CI bootstrap 95 % theo lần lấy mẫu):

| LLM | Order effect A (trước − sau) | Order effect B | QQ |
|---|---|---|---|
| Gộp 6 LLM | **−0.115** [−0.138, −0.092] | −0.028 [−0.058, 0.002] | **0.012** [−0.009, 0.032] |
| llama3.2:3b | −0.229 | −0.116 | 0.052 |
| phi4-mini | −0.212 | −0.217 | 0.103 |
| qwen2.5:3b | −0.146 | −0.029 | 0.077 |
| mistral:7b | −0.086 | 0.042 | −0.016 |
| qwen2.5:7b | −0.029 | −0.028 | −0.003 |
| gemma3:4b | 0.007 | 0.186 | −0.144 |

**Ngụy biện kết hợp** (điểm "cả A và B" > min(A, B)): gộp **72 %** câu trả lời, trung bình vượt 26.7 điểm (Wilcoxon p ≈ 0); từ 35 % (qwen2.5:3b) đến 96 % (gemma3:4b).

**So sánh mô hình (BIC, từng cặp nhãn):** mô hình lượng tử 2-D (3 tham số) **không thắng ở cấu hình nào**; mô hình cổ điển phụ thuộc thứ tự (6 tham số) thắng 25/35, cổ điển thường 10/35 (35 = 7 nhóm × 5 cặp nhãn).

**Đọc kết quả (trung thực):**

1. **Vi phạm xác suất cổ điển là rõ ràng**: có hiệu ứng thứ tự (gộp −0.115, CI không chứa 0) và ngụy biện kết hợp ở 72 % câu trả lời. Không có mô hình cổ điển *không phụ thuộc thứ tự* nào giải thích được cả hai.
2. **Kết quả ủng hộ lượng tử**: gộp 6 LLM, QQ = 0.012 với CI chứa 0 – tức là **đẳng thức QQ đúng trong khi hiệu ứng thứ tự khác 0**, đúng dự đoán không tham số của mô hình lượng tử (Wang & Busemeyer, 2013). Tuy nhiên từng LLM riêng lẻ thì QQ thường khác 0 (gemma −0.14, phi4 +0.10), nên phải viết cẩn thận: "đúng ở mức tổng thể, không đúng ở từng model".
3. **Kết quả bất lợi**: mô hình lượng tử 2-D đơn giản khớp kém (BIC tệ nhất), vì đang khớp **gộp nhiều câu** – mỗi câu có trạng thái khác nhau, một vector chung cho cả cặp nhãn là quá đơn giản. Bản cuối cần khớp theo từng câu (mỗi câu một θ, chung α, β) hoặc mô hình phân cấp.
4. Lưu ý phương pháp: 10 lần lấy mẫu của cùng một LLM không phải 10 "người" độc lập, nên CI theo từng model là quá hẹp; con số tin cậy là CI **gộp 6 model**. Dữ liệu sinh viên vẫn là phần bắt buộc để so người với LLM.

Hạn chế của phân tích hiện tại: phép khớp mô hình đang **gộp các câu** theo từng cặp nhãn; bản cuối nên khớp theo từng câu (hoặc mô hình phân cấp) và dùng hồi quy logistic hỗn hợp (participant, item ngẫu nhiên) cho hiệu ứng thứ tự.

## 2b. Hướng C – LLM với lớp đầu ra theo quy tắc Born (chạy đầu tiên, 13/12/2026)

Mã: `src/quantum_re_nfr/born_head.py`, `scripts/ext_c_train.py`. Qwen2.5-0.5B + LoRA (r = 8, q/k/v/o), 8 epoch, NICE 5-fold; hai lớp đầu ra trên **cùng** backbone, fold, seed:

* **Born**: h → ψ = normalize([W h, 1]); mỗi nhãn sở hữu một khối 4 chiều cố định, rời nhau; s_j = ‖P_j ψ‖², p_j = σ(a_j s_j + b_j).
* **Linear**: lớp tuyến tính thông thường.

| Chỉ số (trung bình 5 fold) | Born | Linear | P(Born tốt hơn) |
|---|---|---|---|
| Macro-F1 | **0.715** | 0.675 | 0.70 |
| Macro-AP | **0.807** | 0.765 | 0.90 |
| LRAP | **0.878** | 0.859 | |
| ECE (thấp tốt hơn) | 0.137 | **0.061** | 0.00 (Linear tốt hơn chắc chắn) |
| Xóa vùng nhãn j: thay đổi các nhãn khác | **0.0000** (đúng tuyệt đối) | 0.0042 | – |
| ERASER comprehensiveness (cao tốt hơn) | 0.136 | **0.169** | 0.02 |
| ERASER sufficiency (thấp tốt hơn) | 0.179 | 0.160 | 0.28 |

**Đọc kết quả:**

1. **Độ chính xác không kém – thậm chí tốt hơn**: +0.04 Macro-F1, +0.04 Macro-AP (đạt yêu cầu "không kém" của đề xuất).
2. **Xóa vùng một nhãn thì chỉ nhãn đó mất**: đúng tuyệt đối (0.0000), lớp tuyến tính thì không. Đạt.
3. **"Ít tự tin sai hơn" – chưa đạt**: ECE thô của Born cao hơn gấp đôi (0.137 so với 0.061), vì s_j bị chặn trong [0, 1] và Σ s_j ≤ 1 nên σ(a s + b) bị nén. Sau khi hiệu chỉnh hậu kỳ **giống nhau cho cả hai lớp** (Platt theo nhãn trên tập validation; chạy lại cùng fold/seed, các chỉ số khác trùng khớp): Born 0.053, Linear 0.061 → **tương đương** (P(tương đương) = 0.58, P(Born tốt hơn) = 0.39). Viết trong bài: "sau hiệu chỉnh, độ tin cậy ngang lớp tuyến tính", không viết "ít tự tin sai hơn".
4. **"Giải thích trung thực hơn" – chưa đạt**: so với lớp tuyến tính, giải thích token của Born kém hơn về comprehensiveness. Phần so với "LLM tự giải thích" (đề xuất) chưa làm.
5. Đây là model 0.5B trên NICE (381 câu); cần lặp lại với bộ ISO 25010 và model 1.5B.

## 3. Trạng thái (cập nhật 13/12/2026, 18:00)

| Hạng mục | Trạng thái |
|---|---|
| Hướng A: mô hình, 2 bộ dữ liệu (NICE + ISO 25010), 3 encoder, CV + few-shot, Bayes | **Xong** |
| Hướng A: ERASER cho giải thích token | **Xong** |
| Bộ dữ liệu đa nhãn thứ hai | **Xong** (ISO/IEC 25010 hierarchical, Mendeley, CC BY 4.0) |
| Hướng B: câu hỏi, phiếu, 6 LLM × 120 câu × 10 mẫu, phân tích | **Xong phần LLM** |
| Hướng B: dữ liệu 24–30 sinh viên | **Chưa** – anh/chị tổ chức; phiếu trong `experiments/direction_b/` |
| Hướng C: lớp Born + LoRA trên Qwen2.5-0.5B, NICE 5-fold, erasure, ECE, ERASER | **Xong bản đầu** |

## 4. Việc còn lại

1. **Thu dữ liệu sinh viên (Hướng B)** – chỉ anh/chị làm được; hỏi khoa về duyệt đạo đức.
2. Hướng B: khớp mô hình lượng tử **theo từng câu** (hoặc phân cấp) thay vì gộp; hồi quy logistic hỗn hợp cho hiệu ứng thứ tự; so người với LLM khi có dữ liệu sinh viên.
3. Hướng A: kiểm định Bayes phân cấp gộp nhiều encoder/bộ dữ liệu cho kết quả few-shot ≤ 2 mẫu; kiểm tra các nghĩa con học được có khớp đặc tính con ISO thật không (bộ ISO có sẵn nhãn đặc tính con); baseline LLM zero-shot prompting.
4. Hướng C: chạy trên bộ ISO 25010 và model 1.5B; so độ trung thực với "LLM tự giải thích" như đề xuất (chưa làm).
5. Viết bài: tiêu đề, abstract mới, đoạn nêu điểm mới so với bài FISAT. Lưu ý thông điệp đã đổi so với đề xuất: lợi thế của mô hình lượng tử là ở **rất ít dữ liệu + tri thức ISO + phép xóa nhãn chính xác**, không phải độ chính xác chung hay "giải thích chính xác" (LR tuyến tính cũng có).

## 5. Bổ sung 15/12/2026 (làm các TODO của bản thảo)

### 5.1 Hướng A – tách tác dụng của tri thức ISO và dạng projector (few-shot ≤ 2 mẫu/nhãn, Macro-F1)

| | NICE mpnet | NICE Qwen-mean | NICE Qwen-st | ISO sub mpnet |
|---|---|---|---|---|
| density, không ISO (`dm_k3_data`) | 0.359 | 0.391 | 0.378 | 0.272 |
| projector, không ISO (`dm_k3_data_projector`, mới) | 0.343 | 0.360 | 0.325 | 0.261 |
| density + ISO (`dm_k3_iso`) | 0.403 | 0.425 | 0.420 | 0.278 |
| projector + ISO (`dm_k3_iso_projector`) | **0.472** | **0.484** | **0.487** | **0.343** |

Kết luận: không có ISO thì projector còn **kém hơn** density; có ISO thì projector hơn +0.06 → +0.07. Lợi thế few-shot là của **tri thức ISO dưới dạng không gian con**, không phải của hình học projector. (`dm_k3_iso` chạy lại trùng khớp tuyệt đối với bản cũ – cùng lần chia.)

### 5.2 Hướng A – nghĩa con có ý nghĩa không? (`scripts/ext_a_subsense_analysis.py`, `ext_a_subsense_tradeoff.py`)

Trên bộ ISO (có nhãn đặc tính con thật), gán mỗi câu vào nghĩa con trội nhất rồi so với đặc tính con thật (ARI):

| Tinh chỉnh | F1 NICE | F1 ISO | Số nghĩa hiệu dụng | ARI |
|---|---|---|---|---|
| không (closed-form) | 0.601 | 0.621 | 2.9 | 0.230 |
| mặc định (λ = 0.1, học trọng số) | 0.702 | 0.718 | **1.8** | **0.011** (≈ ngẫu nhiên) |
| λ = 0.1, cố định trọng số | **0.705** | **0.721** | 2.9 | 0.109 |
| λ = 1, cố định trọng số | 0.660 | 0.684 | 2.9 | 0.202 |

(Gán thẳng vào mô tả ISO gần nhất: ARI 0.264; ngẫu nhiên: 0.001.)

**Phát hiện quan trọng (bất lợi):** mô hình mặc định **làm sụp các nghĩa con** về gần một nghĩa (trọng số lớn nhất ~0.8) → nghĩa con không còn khớp đặc tính con ISO. Đây cũng là lý do k = 3 ≈ k = 1. Cố định trọng số giữ nguyên độ chính xác và khôi phục một nửa ý nghĩa; kéo mạnh về ISO (λ = 1) khôi phục gần hết nhưng mất ~0.02 AP. → Trong bài: "giải thích theo nghĩa con có ý nghĩa chỉ khi điều chuẩn, và có giá phải trả". Hình: `paper/journal/fig_subsense_reg.pdf`.

### 5.3 Hướng B – khớp theo từng câu (`scripts/ext_b_itemfit.py`)

Mô hình lượng tử theo từng câu (mỗi câu một θ, chung φA, φB; đã kiểm tra trên dữ liệu giả lập: nhận ra đúng mô hình lượng tử với chênh BIC > 800) **vẫn thua ở mọi cấu hình**. Thắng theo BIC: "độc lập + dịch chuyển theo vị trí" 31/35 (mỗi câu có P(A), P(B) riêng, trả lời độc lập, nhãn được hỏi sau được cộng một hằng số logit), độc lập 3/35, bão hòa 1/35.
Dịch chuyển khi nhãn A được hỏi sau: +0.34 → +0.95 logit ở cả 5 cặp.

**Kết luận Hướng B (với LLM):** hiệu ứng thứ tự của LLM là **thiên lệch vị trí** đơn giản (câu hỏi thứ hai được nói "Yes" nhiều hơn), không phải phép chiếu phụ thuộc ngữ cảnh kiểu lượng tử. Dữ liệu người vẫn là câu hỏi mở chính.

### 5.4 Hướng A – kiểm định Bayes phân cấp (gộp 4 cấu hình, `scripts/ext_a_hierarchical.py`)
≤ 2 mẫu/nhãn, projector + ISO so với: LR +0.090 (P(δ0 > 0) = 0.89), bản không ISO +0.091 (0.89), projector không ISO +0.118 (0.93), SetFit +0.064 (0.66). Xu hướng nhất quán nhưng **chưa đạt ngưỡng 0.95**. ≤ 5 và ≤ 10 mẫu: không kết luận / tương đương.

### 5.5 Hướng B – hồi quy logistic hỗn hợp (`scripts/ext_b_mixed.py`)
Được hỏi sau làm tăng odds "Yes" ×2.30 (gộp). Theo cặp: 0.59 → 8.56; theo LLM: từ ×0.02 (gemma3, ngược chiều) đến ×19 (phi4-mini). → Thiên lệch vị trí, độ lớn và chiều phụ thuộc LLM.

### 5.6 Hướng C – lớp Born hiệu chỉnh log-odds (`BornLogitHead`)
p = σ(softplus(a)·logit(s) + b) → khi xóa nhãn (s = 0) thì p = 0.

| | NICE 0.5B (5 fold) | ISO 0.5B (3 fold) | NICE 1.5B (3 fold) |
|---|---|---|---|
| Macro-F1 Born-logodds / tuyến tính | **0.747** / 0.675 | **0.614** / 0.590 | 0.721 / **0.734** |
| Macro-AP | **0.822** / 0.765 (P = 0.99) | **0.710** / 0.672 (P = 0.94) | **0.820** / 0.801 (P = 0.74) |
| ECE thô | 0.058 / 0.061 (tương đương) | **0.020** / 0.034 | 0.055 / 0.049 (tương đương) |
| Xóa nhãn: p trên câu dương | 0.49→**0.00** / 0.65→0.50 | 0.44→**0.00** / 0.76→0.50 | 0.52→**0.00** / 0.69→0.50 |
| Ảnh hưởng nhãn khác | **0** / 0.0042 | **0** / 0.0055 | **0** / 0.0033 |
| ERASER comprehensiveness | 0.118 / **0.169** | 0.145 / **0.244** | 0.103 / **0.120** |

Kết luận: lợi thế chính xác chỉ thấy ở model nhỏ (0.5B), mất ở 1.5B; **xóa nhãn hoàn toàn và không ảnh hưởng nhãn khác** đúng ở mọi cấu hình – đây là ưu điểm vững nhất. Giải thích token luôn kém lớp tuyến tính.

### 5.7 So với LLM tự giải thích (`scripts/ext_c_selfexplain.py`, qwen2.5:3b, NICE)
Trên các cặp mỗi mô hình chấp nhận: LLM tự giải thích hơn ngẫu nhiên (sufficiency +0.28, comprehensiveness +0.20); giải thích Born hơn ngẫu nhiên (+0.25, +0.15). → **Born không trung thực hơn** LLM tự giải thích; ưu điểm là chính xác, không tốn thêm lượt suy luận, luôn có. LLM chỉ chấp nhận 40/101 nhãn đúng.
