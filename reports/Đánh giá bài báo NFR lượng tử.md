# Số liệu khớp repo, nhưng claims cần viết lại

Bản draft v0.3 "Beyond Metaphor…" **trung thực về số liệu**: mọi con số trong Table 1–8 và các số chính trong text đều tính lại được từ file kết quả thô trong repo (commit `2855da7`). Sai lệch không vượt quá làm tròn, và không có dấu hiệu số bịa ([repo: reports/ext_a, ext_b, ext_c](reports/)). Tuy vậy, bài **chưa đủ chuẩn một bài Q3 mở rộng**. Về lượng thì đủ: khoảng 8,400 từ mới so với khoảng 5,000 từ của bài hội nghị FISAT. Về chất thì chưa, vì ba lý do. Thứ nhất, abstract và phần Contributions còn quảng bá những gì kết quả không ủng hộ: "density matrix clearly beats the conference model", "provably contains… k=1", "order effects are robust". Thứ hai, còn thiếu các đối chứng then chốt mà proposal đã hứa: baseline LLM, baseline cổ điển được cấp cùng tri thức ISO, và head tuyến tính có cùng cấu trúc khối. Thứ ba, Direction B không có người tham gia, còn Direction C chỉ chạy một seed với 3–5 fold. Ba hướng A, B, C **không mâu thuẫn về kết quả**, vì cả ba cùng cho thấy cấu trúc lượng tử ít hoặc không đóng góp. Chúng **mâu thuẫn về cấu trúc mô hình và giọng văn**: C dùng các khối trực giao nên không thể biểu diễn order effect hay chồng lấn nhãn, trong khi A và B lấy chồng lấn làm trung tâm. Câu "link to Direction B" chỉ là lời nói, không có thí nghiệm nào đứng sau. Khả năng được nhận phụ thuộc chủ yếu vào việc làm sạch claims và bổ sung đối chứng, không phụ thuộc vào kết quả âm. Khoảng 3–4 tuần công sức, xếp trước Tết (~06/02/2027), là đủ để có một bài "empirical audit" bảo vệ được trước hạn nộp 02–03/2027.

*Nguồn: ba ghi chú nghiên cứu trong `research_notes/Đánh giá bài báo NFR lượng tử/` (repo_verification.md, proposal_coherence.md, q3_criteria_literature.md). Các đường dẫn file là đường dẫn trong repo. Các ước lượng công sức, power và lịch là nhận định, không phải dữ liệu.*

## Mười bốn phép tính lại độc lập đều khớp bảng

Việc kiểm chứng tính lại trực tiếp từ CSV bằng pandas/scipy, không dựa vào văn bản bài báo. Table 1 khớp `reports/ext_a/full/*_folds.csv`. NICE và PROMISE_exp thực sự chạy **10×10 = 100 fold mỗi model**, ISO chạy **3×10 = 30 fold**. Ví dụ: NICE/mpnet projector 0.692 và LR 0.689; PROMISE/Qwen-mean projector 0.692 và LR 0.722; FISAT hybrid 0.6178 ([nice_full_all-mpnet-base-v2_folds.csv](reports/ext_a/full/nice_full_all-mpnet-base-v2_folds.csv)). Few-shot n≤2 cho 0.472/0.484/0.487, SetFit 0.412. Hierarchical Bayes (Table 3) khớp `reports/ext_a/hierarchical_fewshot.csv`. Ở Direction B, file thô có **50,400 dòng và 568 NaN**, Δ_A = −0.1152, q = +0.0117, tỷ lệ conjunction 72.19% trên 6,868 bộ ba. Số lần thắng theo BIC là 25/10 cho mô hình pooled và 31/3/1 cho mô hình item-level ([llm_responses.csv](experiments/direction_b/llm_responses.csv)). Ở Direction C, log-odds Born đạt **0.7474 (s.d. 0.017)** so với linear **0.6747 (s.d. 0.066)**, khớp `reports/ext_c/v2/nice_Qwen2.5-0.5B_folds.csv`. Bản chạy lại trùng bản gốc đến 4 chữ số. Prop. 1 có unit test pass (`test_k1_reduces_to_fisat_projection`, atol 1e-10).

"Khớp" không có nghĩa là "không có vấn đề". Phép kiểm tra phát hiện **sáu điểm yếu thực chất**, đều nằm ở thiết kế và tái lập, không ở số liệu.

**(1) Selection bias.** Pilot report ghi rõ việc chọn projector và encoder Qwen-mean làm "mô hình chính" *sau khi* xem kết quả trên NICE, rồi "xác nhận" lại trên chính 381 câu NICE ([docs/journal_extension_pilot_report.md](docs/journal_extension_pilot_report.md)).

**(2) Baseline không được tune.** LR dùng `C=1`, SVM để mặc định, SetFit chỉ 1 epoch, trong khi mô hình đề xuất có khoảng 9 biến thể và siêu tham số tinh chỉnh qua pilot ([scripts/ext_a_run.py](scripts/ext_a_run.py)).

**(3) Mô tả tập item sai.** Số item mang cả hai nhãn mỗi cặp thực tế là **6/4/6/5/8 (29/120)**, không phải "8 carrying both" như bài viết ([items.csv](experiments/direction_b/items.csv)).

**(4) Truncation có hệ thống.** Script đặt `num_predict=8` nên câu trả lời bị cắt; 568 lỗi parse là artefact có hệ thống (missing not at random), không phải nhiễu ngẫu nhiên ([scripts/ext_b_llm_survey.py](scripts/ext_b_llm_survey.py)).

**(5) Claim mô phỏng không tái lập được.** Câu "BIC margin >800 khi mô phỏng" **không có script hay log**; con số 800 chỉ xuất hiện trong pilot doc.

**(6) Erasure so sánh bất đối xứng.** Born xoá khối *bên trong head*, còn linear chiếu bỏ hướng khỏi **h** *trước head*. Ngoài ra p_j≈0 chỉ là hệ quả của việc clamp 1e-6 ([src/quantum_re_nfr/born_head.py](src/quantum_re_nfr/born_head.py)).

Về tái lập, còn các khoảng trống sau. Repo không chứa dữ liệu thô, và script tải không tải được ISO. Hai trong bảy test cần torch. `born_head.py` chưa có test. `requirements-extension.txt` lệch phiên bản với file lock. Model Ollama không ghi digest. Header của main.tex vẫn ghi "v0.1".

Một điểm nữa: ARI 0.011 không phải "gần ngẫu nhiên" mà là **suy biến**. Một sub-sense nuốt toàn bộ mẫu nên ARI = 0 theo định nghĩa ([subsense_validity.csv](reports/ext_a/subsense_validity.csv)).

## Bài đạt ngưỡng "mở rộng" về lượng, chưa đạt về chất

Quy ước phổ biến cho bài mở rộng là **≥30% nội dung mới**, phải trích bài gốc và nêu rõ phần tăng thêm ([Springer LNCS](https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines); [IOP](https://publishingsupport.iopscience.iop.org/questions/expanding-a-cs-proceedings-article-for-journal-publication/)). Đây không phải quy tắc phổ quát: IEEE chỉ yêu cầu "sufficient material beyond" ([ComSoc](https://comsoc.org/publications/journals/ieee-tcom/information-authors/conference-vs-journal-papers)). Ngưỡng 30% của EAI mới chỉ thấy qua kết quả tìm kiếm, chưa xác nhận từ trang chính sách ([EAI](https://eai.eu/?p=3224)).

Draft có mục "Relation to the conference paper" liệt kê 6 điểm mới. Phần tái dùng gần như chỉ có Sec. 3, nên rủi ro self-plagiarism thấp. Câu "all… new" thì quá tuyệt đối, và bài chưa chạy similarity check.

Đối chiếu với proposal, draft **giao được khoảng một nửa**:

| Lời hứa trong proposal | Giao trong v0.3 | Mức |
|---|---|---|
| Baseline LLM + SetFit | Chỉ có SetFit; **không có LLM zero/few-shot**, không có NoRBERT | ✗ |
| A: k>1 tốt hơn mô hình cũ | k=3 ≡ k=1 (P(ROPE) 0.43–0.67); k_eff≈1.8; lợi ích đến từ centring/anchor/Platt/embedding | ✗ |
| A: thắng SVM/SetFit khi ≤10 mẫu/nhãn | Chỉ thắng ở n≤2; P(δ0>0) = 0.89–0.93 < 0.95 | ◐ |
| B: 20–30 sinh viên | **0 người** | ✗ |
| B: 5–8 LLM, ~120 item | 6 LLM ≤7B, 120 item (stratum hai nhãn thiếu) | ◐ |
| C: LoRA 0.5–3B, accuracy không kém | 0.5B 5 fold; 1.5B 3/5 fold; không có 3B; 1 seed | ◐ |
| C: ít tự tin sai hơn | ECE thô 0.058 vs 0.061, tương đương | ✗ |
| C: giải thích trung thực hơn LLM tự giải thích | Không chứng minh; Table 8 dùng projector của A, không phải head của C | ✗ |
| C: xoá một nhãn chỉ ảnh hưởng nhãn đó | Đạt (side effect 0.0000), nhưng là hệ quả hiển nhiên của kiến trúc | ✓ (giá trị thấp) |
| ~150 requirement tự viết | Không làm | ✗ |

Theo kỳ vọng của reviewer SE/RE năm 2026, kết quả âm vẫn đăng được, với điều kiện bài "vượt ra ngoài 'we tried and failed'" và giải thích được vì sao kết quả âm ([SANER 2027 RR track](https://conf.researchr.org/track/saner-2027/saner-2027-registered-report-track)). Reviewer gần như chắc chắn sẽ nêu ba điểm.

**Thiếu baseline LLM.** Văn liệu NFR đã có nhiều đánh giá GPT/LLM zero/few-shot trên PROMISE ([arXiv 2311.11547](https://arxiv.org/html/2311.11547v2); [arXiv 2504.16768](https://arxiv.org/html/2504.16768v1)).

**Born head không mới tự thân.** Guidotti & Ferrara đã có head dựa trên Born rule ([NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c88d0c9bea6230b518ce71268c8e49e0-Abstract.html)). Một preprint 2026 thậm chí báo cáo Born head làm calibration *tệ hơn* ([arXiv 2602.15283](https://arxiv.org/abs/2602.15283)).

**Đối chứng erasure là straw-man.** So với LEACE/INLP, đối chứng hiện tại không công bằng ([arXiv 2306.03819](https://arxiv.org/html/2306.03819v4)).

Về chọn tạp chí: quartile chưa được xác minh từ Scimago/JCR. IET Software (RE+ML) được Peeref ghi là JCR Q3 ([Peeref](https://www.peeref.com/journals/3458/iet-software)). Tạp chí Requirements Engineering là Q2 ([SciJournal](https://scijournal.org/requir-eng)). Cần tự kiểm tra quartile của đúng tạp chí EAI mục tiêu trước khi nộp.

## A, B, C nhất quán về kết quả, xung đột về cấu trúc

Kết quả của ba hướng cùng một chiều. Ở A, lợi ích đến từ ISO prior cộng điều kiện ít dữ liệu, không đến từ density matrix. Mô hình thắng few-shot là **projector**, và chỉ thắng khi có ISO prior; không có prior thì projector *tệ hơn* density matrix từ 0.011 đến 0.053. Ở B, order effect của LLM là **position bias cổ điển**: `indep_item_order` thắng 31/35 fit, `quantum_item` không bao giờ được chọn. Kết quả này phù hợp với văn liệu về LLM-judge ([Shi et al.](https://arxiv.org/abs/2406.07791v9)). Ở C, cải thiện đến từ **hàm hiệu chỉnh log-odds** (ECE 0.137 → 0.058), không đến từ quy tắc Born. Bản thân p_j = σ(a·logit(s_j)+b) cũng không còn là xác suất Born.

Mâu thuẫn thật nằm ở ba chỗ.

**(i) Cấu trúc mô hình.** C dùng các khối trực giao, nên P_iP_j = 0. Hệ quả là Pr(a then b) = 0 với mọi cặp nhãn, và C **không thể** biểu diễn order effect, giao thoa hay conjunction. Đây chính là giới hạn cổ điển, vì mọi projector khi đó giao hoán. Vậy mà Discussion lại ca ngợi "orthogonal label subspaces" như một lợi thế lượng tử. Trong khi đó, Intro coi "overlap between labels" là bản chất của miền bài toán.

**(ii) Các liên kết chỉ có trên lời.** Sec. 4.2 hứa "link to Direction B", nhưng B chỉ khớp một mô hình đồ chơi 2-D trên tần suất gộp; không dùng projector đã học của A. C cũng không dùng ISO prior hay density matrix của A. Thực chất đây là **ba mini-paper dưới một câu hỏi chung**.

**(iii) Giọng văn.** Thân bài báo cáo kết quả âm trung thực, nhưng abstract, Contributions và Discussion vẫn mang giọng dương. Câu kết "quantum structure helps where a structured prior and exact subspace operations matter" vượt quá bằng chứng, vì cả hai yếu tố đó đều không đặc thù lượng tử. Câu "QQ pattern suggests quantum probability is a reasonable descriptive language" mâu thuẫn trực tiếp với "quantum models fit worse". Thêm nữa, QQ "holds" chỉ là *không bác bỏ*, chưa phải tương đương: 2/5 cặp có CI loại trừ 0. Một preprint 2026 chỉ ra cơ chế cổ điển cũng thoả QQ ([arXiv 2607.17219](https://arxiv.org/abs/2607.17219)); preprint này chưa được peer-review và chưa đọc bản đầy đủ.

Riêng con số conjunction 72.2% cần đặt cạnh mức nhiễu. Nếu ba rating là nhiễu thuần, trao đổi được với nhau, thì P(rating(A∧B) > min) = **2/3 ≈ 66.7%** (suy diễn toán, chưa kiểm bằng mô phỏng). Như vậy 72.2% gần như ngang mức nhiễu. Wilcoxon "p<10⁻¹⁰" chỉ so với 0, không so với mức nền này.

Kết luận cho câu hỏi (3): ba hướng **có thể sống chung** nếu bài được đóng khung lại thành *audit*: "ba nơi lượng tử có thể giúp, và nó có giúp không?". Điều kiện là mỗi hướng có đối chứng cổ điển tương ứng. Ngoài ra cần hoặc làm thí nghiệm nối thật (A→B: dự đoán Δ và q từ projector đã học; C với khối chồng lấn so với khối trực giao), hoặc xoá các câu liên kết.

## Mười hạng mục cải thiện, xếp theo tác động lên khả năng được nhận

Công sức và tác động là ước lượng chủ quan. Ký hiệu tác động: +++ lớn, ++ vừa, + nhỏ.

| # | Hạng mục | Việc cụ thể | Công sức | Tác động |
|---|---|---|---|---|
| 1 | Đồng bộ claims | Bỏ "provably contains/clearly beats/robust"; giới hạn Prop. 1 thành "projection score"; sửa "equivalent" theo tiêu chí P(ROPE)≥0.95; tách ISO prior khỏi density matrix; abstract ≤220 từ; bỏ các cụm nội bộ "our extension plan", "(pending a hierarchical test)"; đổi "ARI close to random" thành "collapsed"; sửa "8 carrying both" thành 6/4/6/5/8; xoá câu "link to B" nếu không làm hạng mục #6 | 2–3 ngày | +++ |
| 2 | Đối chứng cho A | LR/SVM/SetFit có thêm mô tả ISO làm mẫu train; zero-shot ISO-cosine; ICL few-shot bằng Qwen/Llama ≤8B (n=2/5/10); tune C cho baseline; dedup nội bộ ISO + group-aware CV; thêm 1–2 dataset (Tera-PROMISE…); ≥30 support draw cho n≤2 | 4–6 ngày | +++ |
| 3 | Củng cố C | 5 fold đầy đủ × ≥3 seed cho 0.5B và 1.5B, ISO đủ epoch; block-linear head (r=4), cosine head, logit-gate; LEACE/INLP làm baseline erasure + probe rò rỉ; lưu checkpoint để làm lại Table 8 với đúng head của C | 5–8 ngày, ~30–60 GPU-giờ | ++/+++ |
| 4 | B: người hoặc hạ khung | Nộp ethics ngay; N≥60 (lý tưởng 90–120), mixed-effects, TOST ±0.05 cho QQ, thang xác suất cho CONJ. Nếu ethics chưa xong trước giữa 01/2027: đổi RQ3 thành "LLM annotation order-bias audit", chuyển phần người sang future work | 4–6 tuần lịch | +++ nếu có người; ++ nếu hạ khung sạch |
| 5 | Sửa phân tích B | Tăng `num_predict`, audit parse; mốc so sánh 2/3 + test–retest cho CONJ; tính q mà mô hình cổ điển ngụ ý; mô hình quantum linh hoạt hơn (≥3-D, projector theo item) hoặc hạ claim; CI cluster theo item; thêm 1 model ≥14B; đưa script mô phỏng recoverability vào repo | 2–4 ngày | ++ |
| 6 | Liên kết A↔B, C↔A (tuỳ chọn) | Dự đoán Δ, q từ P_A, P_B đã học; biến thể C với khối chồng lấn | 3–4 ngày | +/++ |
| 7 | Thống kê | Nêu rõ "4 cấu hình / 2 dataset" cho hierarchical; hiệu chỉnh đa so sánh (Holm/FDR); nested selection hoặc khai báo ngân sách tuning; thống nhất giao thức | 2–3 ngày | ++ |
| 8 | Trình bày và tuân thủ EAI | Bọc bảng 2×2 thành Table; sửa "PROPE"; hoàn thiện ref [1], [23], [24]…; footnote "extended version" + bảng phần mới/phần tái dùng; template EAI; thêm 2–3 hình (learning curve, forest plot, erasure); chạy similarity check; khai báo AI; đổi "participants" thành "runs" | 1–2 ngày | ++ |
| 9 | Related work | Các nghiên cứu LLM/few-shot NFR, position bias, Guidotti 2022 / Jafari 2026, LEACE/INLP, Kang 2026 | 1–2 ngày | +/++ |
| 10 | Tái lập | Makefile/`run_ext_all`, bảng ánh xạ Table → script → CSV, thống nhất requirements, test cho `born_head.py`, ghi digest Ollama | 1–2 ngày | + |

**Lịch đề xuất (từ 19/12/2026).**

| Tuần | Thời gian | Việc |
|---|---|---|
| 1 | 22–28/12 | Nộp ethics; làm #1; bắt đầu chạy #2 |
| 2–3 | 29/12–11/01 | #3 chạy nền trên GPU; làm #5 và #7; pilot người (5 người) |
| 4–5 | 12–25/01 | Thu thập dữ liệu người, hoặc quyết định hạ khung B; làm #9 và #10 |
| 6 | 26/01–02/02 | Phân tích; viết lại abstract, B và Discussion |
| — | trước Tết (~06/02) | Review nội bộ |
| — | cuối 02 – đầu 03/2027 | Làm #8, chạy similarity check, viết cover letter, nộp |

Ngày Tết lấy theo âm lịch, chưa tra nguồn.

**Gói tối thiểu nếu thiếu thời gian:** #1 + #2(i–iii) + phần đối chứng cấu trúc của #3 + #8 + hạ khung B.

## Conclusion

Rủi ro lớn nhất của bài không phải là kết quả âm mà là **claim hygiene**. Reviewer chỉ cần đặt Contribution 1 cạnh Table 1/5, hoặc Contribution 5 cạnh Table 7, là thấy độ vênh. Vì số liệu đã chắc, chiến lược tốt nhất là chuyển hẳn sang khung "testing the metaphor". Khung này không chỉ hợp với dữ liệu mà còn biến kết quả âm thành đóng góp chính: phần lớn lợi ích "lượng tử" thực ra là prior từ ISO cộng hiệu chỉnh xác suất, và order effect của LLM là position bias.

Bài chỉ trở nên thuyết phục khi mỗi hướng có một đối chứng cổ điển được cấp *cùng thông tin* (ISO prior, cấu trúc khối, mốc nhiễu cho CONJ). Thiếu các đối chứng này, mọi diễn giải đều có thể bị đọc là "quantum-themed repackaging". Có các đối chứng này, bài trở thành một tài liệu tham chiếu hữu ích cho cả cộng đồng quantum-inspired NLP lẫn cộng đồng RE.

Những điểm còn chưa chắc chắn:

- Quartile và chính sách mở rộng cụ thể của tạp chí EAI mục tiêu chưa được xác minh.
- Chưa chạy similarity check.
- Chưa build được LaTeX trong môi trường kiểm tra.
- Các con số power cho nghiên cứu người là xấp xỉ tay, bỏ qua clustering; cần mô phỏng đúng thiết kế.
