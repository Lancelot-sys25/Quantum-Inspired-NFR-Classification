# Tiêu chí Q3 journal (mở rộng từ conference) và vị trí của draft NFR quantum-inspired trong literature

Ghi chú: ~15 tool calls, WebSearch snippets (chưa mở full text từng paper). Ngày hiện tại 2026-12-19. Số liệu quartile KHÔNG kiểm chứng được từ nguồn chính thức (Scimago/JCR) → ghi rõ ở Gaps. Một số arXiv ID 2026 (26xx.xxxxx) là preprint chưa peer-review.

## 1. Tiêu chí chấp nhận điển hình của Q3 journal & reviewer sẽ flag gì với draft này

### Takeaway
Q3 journal SE/RE/NLP thường chấp nhận kết quả khiêm tốn nếu có: novelty rõ (dù incremental), thiết kế thực nghiệm chặt (multiple datasets, seeds, statistical tests, strong baselines), reproducibility (code/data/artifact), threats to validity, và disclosure AI/ethics. Draft hiện tại (≈ tương đương logistic regression trên cùng embeddings, lợi thế chỉ ở n≤2 nhãn/label, 2 dataset multi-label, Direction B chỉ LLM, backbone 0.5B, thiếu LLM/SetFit baselines) có nhiều điểm yếu mà reviewer gần như chắc chắn flag; "negative/null result" vẫn publish được nếu framing đúng.

### Cited Findings
- JSS scope: AI/data analytics áp dụng cho SE; yêu cầu evidence cho claims (empirical studies, simulation, formal proofs...) — [Elsevier JSS](https://shop.elsevier.com/journals/journal-of-systems-and-software/0164-1212); xem thêm [journalmetrics.org](https://www.journalmetrics.org/journal/journal-of-systems-and-software-2)
- Negative results trong SE: registered reports đã được dùng tại MSR (2020), 3 conference và 2 journal gồm EMSE; protocol được review trước, kết quả publish dù hypothesis không được ủng hộ — [arXiv 2602.09292 (OSF RR template)](https://arxiv.org/abs/2602.09292); [ICSME 2026 RR track](https://conf.researchr.org/track/icsme-2026/icsme-2026-registered-reports)
- SANER 2027 RR/negative-result call: bài negative phải "vượt ra ngoài 'we tried and failed'", phải đưa ra insight (vì sao negative) — [SANER 2027 RR track](https://conf.researchr.org/track/saner-2027/saner-2027-registered-report-track)
- COPE (02/2023): AI tool không thể là author; tác giả phải disclose AI nào, dùng ra sao, và chịu trách nhiệm nội dung — [COPE](https://publicationethics.org/node/56046)
- Elsevier: cho phép AI hỗ trợ viết nếu disclose trong declaration riêng lúc submit (tên tool + mục đích); không cho AI tạo/sửa ảnh; policy cập nhật 10/2025 — [Elsevier generative AI policies for journals](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals)
- Hooker et al.: ROAR – nhiều feature-importance estimator kém hơn random khi remove-and-retrain; Madsen et al. 2021: ROAR hỏng khi dataset redundant (đề xuất Recursive ROAR/RACU) — [arXiv 1806.10758](https://arxiv.org/abs/1806.10758); [arXiv 2110.08412](https://arxiv.org/abs/2110.08412)

### Inferences (reviewer sẽ flag – danh sách ưu tiên)
1. **Novelty yếu**: "equivalent to LR on same embeddings" → head mới không thêm giá trị ngoài regime n≤2. Phải đổi claim: từ "method vượt trội" sang "characterization of when subspace/Born head helps (ultra-low-shot) và khi nào không".
2. **Regime claim thiếu power**: lợi thế ở n≤2/label cần nhiều seeds/draws (≥30 random support sets), CI bootstrap, paired tests (Wilcoxon/permutation) có hiệu chỉnh đa so sánh, effect size; báo cáo variance của việc chọn support examples.
3. **Chỉ 2 dataset multi-label**: yếu về generalization; nên thêm PROMISE/PROMISE_exp, NFR-Review/NFR-SO, SecReq, và 1 dataset ngoài domain; hoặc hạ claim.
4. **Thiếu baseline hiện đại** (proposal đã hứa LLM + SetFit): reviewer 2026 sẽ coi là lỗi nghiêm trọng (xem mục 4).
5. **Backbone 0.5B**: chỉ 1 cỡ/1 họ model → cần ≥2–3 backbone (encoder như BERT/SBERT/bge, và decoder 0.5B–8B) để chứng minh không phải artefact.
6. **Direction B chỉ LLM, không người**: nếu claim là "quantum order effects trong judgment", LLM-only chỉ trả lời câu hỏi về LLM, không về cognition người; phải đổi framing (xem mục 5) và kiểm soát position bias.
7. **Explainability/faithfulness**: nếu dùng deletion/comprehensiveness-sufficiency kiểu ERASER thì bị phê out-of-distribution deletion; cần ROAR-like hoặc kiểm chứng với human rationale, và báo giới hạn.
8. **Reproducibility**: code + seeds + split + prompt templates + model versions + artifact (Zenodo DOI); với LLM: temperature, API/model snapshot.
9. **Threats to validity** (internal/external/construct/conclusion) và **AI-use disclosure** bắt buộc.
10. **Contradiction giữa 3 hướng** (xem Inference mục 3 & 5): nếu hướng A (subspace head) tuyên bố quantum structure có ích còn B/C không ủng hộ hoặc diễn giải bằng position bias, cần thống nhất narrative.

### Gaps
- Không có nguồn chính thức nào liệt kê "checklist acceptance Q3" chung; phần trên là suy luận từ scope/policy cụ thể của JSS, EMSE/RR tracks, COPE, Elsevier.

## 2. Quy tắc mở rộng conference → journal

### Takeaway
Ngưỡng ~30% nội dung mới là quy ước phổ biến (Springer CS proceedings, VLDB, IOP; nhiều nguồn gán cho EAI) nhưng KHÔNG phải quy tắc phổ quát; IEEE yêu cầu "substantial/sufficient new material" và để society/editor quyết. Luôn cite bản conference, nêu rõ phần tăng thêm (explicit statement of increment), khai báo trong cover letter.

### Cited Findings
- Springer CS proceedings guidance: extension cần ≥30% new material, phải cite bài gốc và nêu rõ increment — [Springer LNCS guidelines](https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines)
- VLDB Journal: overlapping/extended cần ≥30% significant new content và báo editor — [Springer VLDBJ guidelines](https://link.springer.com/journal/778/submission-guidelines) (nội dung lấy từ tóm tắt search; chưa mở trang)
- DMKD: không có % cố định, cần "significant contribution beyond the conference paper", acknowledge và giải thích extension — [DMKD guidelines](https://link.springer.com/journal/10618/submission-guidelines)
- IEEE: conference paper có thể "evolve" thành journal paper nếu có peer review chuẩn và "sufficient material beyond"; ngưỡng định lượng do society quyết; ComSoc không có ngưỡng; IEEE Trans. Education flag overlap >30% — [ComSoc](https://comsoc.org/publications/journals/ieee-tcom/information-authors/conference-vs-journal-papers); [IEEE ToE](https://ieee-edusociety.org/node/1415)
- Một nguồn nói EAI yêu cầu ≥30% nội dung mới; IOP cũng ≥30% — qua search tổng hợp ([EAI help page](https://eai.eu/?p=3224), [IOP](https://publishingsupport.iopscience.iop.org/questions/expanding-a-cs-proceedings-article-for-journal-publication/)) — CHƯA xác nhận được trang chính sách EAI cụ thể
- IC_ASET 2020 (IEEE Xplore) screening: tổng similarity ≤30%, một nguồn đơn ≤10% — đây là quy tắc của hội nghị đó, không phải của EAI — [IEEE ASET](https://attend.ieee.org/aset/plagiarism)
- EAI Endorsed Transactions: double-blind review, CC BY-NC-SA 4.0 — [EAI benefits](https://publications.eai.eu/index.php/airo/benefits)

### Inferences
- An toàn: ≥40% nội dung mới *về khoa học* (baselines mới, dataset mới, ablation, phân tích thống kê, Direction B/C mở rộng), không tính viết lại. Similarity report: mục tiêu <25–30% tổng, <5–10%/nguồn đơn (heuristic, không phải rule chính thức), trừ Related Work/Method được paraphrase thật.
- Cần: cite conference version ngay Introduction, bảng "what's new vs conference", cover letter khai báo, xin permission/copyright nếu conference publisher yêu cầu (Springer/IEEE/ACM).

### Gaps
- Không tìm thấy trang author guideline EAI chính thức ghi rõ "30%". Cần đọc trực tiếp guideline của tạp chí EAI cụ thể (ví dụ EAI Endorsed Trans. on AI and Robotics / Context-aware Systems) trước khi nộp. Elsevier policy về extension không được truy xuất.

## 3. Journal ứng viên (Q3) và scope

### Takeaway
Không xác minh được danh sách Q3 chắc chắn cho 2025–2026; quartile thay đổi theo năm và theo hệ (Scimago vs JCR). Dưới đây là ứng viên *theo scope*, quartile chỉ mang tính tham khảo.

### Cited Findings
- IET Software: scope nêu rõ requirements engineering và machine learning; Peeref ghi JCR 2024 Q3 (Software Engineering) — [Peeref](https://www.peeref.com/journals/3458/iet-software); [journalmetrics](https://www.journalmetrics.org/journal/iet-software). Hai nguồn không cùng phương pháp.
- Requirements Engineering (Springer): SJR 2025 0.798, **Q2** (không phải Q3) — [SciJournal](https://scijournal.org/requir-eng)
- International Journal of Software Engineering and Knowledge Engineering: Q3, SJR 0.281 (năm không rõ) — [Scimago page](https://www.scimagojr.com/journalrank.php?page=1004) (snippet; năm chưa xác nhận)
- JSS: JCR Q1 theo aggregator (quá cao so với Q3, không phải target) — [journalmetrics](https://www.journalmetrics.org/journal/journal-of-systems-and-software-2); EMSE (JIF 3.6, 2024) và IST: không tìm thấy quartile — [Springer EMSE](https://link.springer.com/journal/10664); [IST](https://shop.elsevier.com/journals/information-and-software-technology/0950-5849)

### Inferences
- Ứng viên theo fit scope: **IET Software** (RE+ML; Q3 theo Peeref), **EAI Endorsed Transactions** (nếu repo gốc đã ở EAI – cần kiểm quartile Scopus/Scimago), tạp chí applied-NLP/AI Q3 (ví dụ Natural Language Engineering, Journal of Intelligent & Fuzzy Systems, Applied Sciences/Computers MDPI – CHƯA kiểm chứng quartile, cân nhắc chất lượng/predatory risk), tạp chí quantum-inspired (Quantum Machine Intelligence, Entropy – chưa kiểm chứng). Nếu các hướng A/B/C đều có phần cognitive-quantum, một venue "AI + cognition" có thể hợp hơn venue RE thuần.
- Bài hiện chưa đủ mạnh cho Q1/Q2 như JSS/EMSE/RE journal.

### Gaps
- Không truy cập được Scimago/JCR dữ liệu 2025 thực tế; cần người dùng kiểm trực tiếp scimagojr.com (lọc 2025) và Clarivate JCR; kiểm tra Scopus index còn hiệu lực (journal bị discontinued).

## 4. Related work cần có / cần phân biệt

### Takeaway
Literature RE đã có: NoRBERT, PRCBERT, zero-shot (Alhoshan), few-shot (Nayak), nhiều đánh giá ChatGPT/GPT-4/LLM trên PROMISE, nên reviewer 2026 kỳ vọng baseline LLM zero/few-shot. Born-rule heads và density-matrix text classification đã tồn tại → "Born-rule head" KHÔNG novel tự thân; chỉ novelty ở việc áp dụng/regime/orthogonal subspace + nhiều label.

### Cited Findings
**NFR/LLM:**
- NoRBERT (Hey et al., KIT; có version sửa lỗi evaluation, nên cite bản đã sửa) — [KIT publications](https://publikationen.bibliothek.kit.edu/1000124657/123964583)
- PRCBERT (Luo, Xue et al., ASE 2022): prompt learning, tốt hơn NoRBERT/MLM-BERT khá nhẹ trên PROMISE, NFR-Review, NFR-SO; zero-shot F1 53.27%/72.96% trên NFR-Review/NFR-SO — [PRCBERT PDF](https://yinxingxue.github.io/papers/ASE2022PRCBERT%20Prompt%20Learning%20for%20Requirement%20Classification%20using%20BERT-based%20Pretrained%20Language%20Models.pdf)
- Zero-shot RE classification (Alhoshan, Ferrari, Zhao) — [arXiv 2302.04723](https://ar5iv.labs.arxiv.org/html/2302.04723)
- Few-shot RE classification (Nayak & Timmapathini) — [arXiv 2302.06951](https://arxiv.org/pdf/2302.06951.pdf)
- ChatGPT gpt-3.5/gpt-4 zero- & few-shot FR/NFR vs SVM/LSTM — [arXiv 2311.11547](https://arxiv.org/html/2311.11547v2)
- Prompt-based LLMs (zero/few-shot, persona, CoT) trên PROMISE & SecReq vs fine-tuned transformer — [arXiv 2504.16768](https://arxiv.org/html/2504.16768v1); [arXiv 2509.13868](https://arxiv.org/html/2509.13868v1)
- >400 experiments: generative model kém hơn ở multi-class, All-Mini (non-generative) tốt hơn ở binary — nguồn tổng hợp qua search, cần kiểm lại paper gốc (xác định từ kết quả arXiv 2509.13868/2504.16768)
- Benchmark + LLM comparison for NFR with XAI — [arXiv 2510.18096](https://arxiv.org/pdf/2510.18096)
- ChatGPT zero-shot requirements information retrieval — [arXiv 2304.12562](https://arxiv.org/pdf/2304.12562)
- SetFit vs vanilla FT vs PET trên SE classification tasks (Helmeczi, Cevik, Yildirim) — [arXiv 2306.08058](https://arxiv.org/html/2306.08058v1); không thấy SetFit cho NFR cụ thể

**Quantum-inspired NLP / Born heads:**
- Guidotti & Ferrara, "Text Classification with Born's Rule", NeurIPS 2022 — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c88d0c9bea6230b518ce71268c8e49e0-Abstract.html)
- Jafari et al. 2026: Born-rule measurement head thay softmax làm calibration tệ hơn (ECE 0.0819), unitary variant tốt hơn; preprint under review — [arXiv 2602.15283](https://arxiv.org/abs/2602.15283) → rất liên quan, cần cite và phân biệt
- BERT-Residual quantum language model dùng density matrix cho text classification — xuất hiện trong search nhưng chưa xác định citation đầy đủ (Gap)
- lambeq (QNLP toolkit) — [arXiv 2110.04236](https://arxiv.org/pdf/2110.04236); QNLP review — [arXiv 2504.09909](https://arxiv.org/html/2504.09909v2)
- Sordoni/Nie/Bengio (2013), Zhang et al. CNM/QPDN, Li et al.: search không trả được — cần cite từ kiến thức nền, chưa xác minh URL

**Concept erasure vs subspace heads:**
- LEACE, closed-form, chặn mọi linear classifier, NeurIPS 2023 — [arXiv 2306.03819](https://arxiv.org/html/2306.03819v4)
- INLP (Ravfogel et al.): chiếu lên nullspace lặp; linear guardedness ≠ independence (MLP vẫn có thể recover) — theo tóm tắt trong [arXiv 2306.03819](https://arxiv.org/html/2306.03819v4); [arXiv 2506.10703](https://arxiv.org/html/2506.10703v2)

**Faithfulness:**
- ERASER (DeYoung et al. 2020): comprehensiveness/sufficiency; nêu đo faithfulness còn mở — [arXiv 1911.03429](https://arxiv.org/pdf/1911.03429)
- ROAR/Recursive ROAR (xem mục 1); Jacovi & Goldberg 2020 (định nghĩa faithfulness) không truy xuất trực tiếp — chỉ thấy được cite trong [arXiv 2110.08412](https://arxiv.org/abs/2110.08412)

### Inferences
- Phải so sánh: LR/linear-probe, SetFit, fine-tuned NoRBERT-style, prompt LLM zero/few-shot cùng open models (Qwen/Llama cỡ 0.5B–8B) *và* ít nhất một LLM lớn (GPT-4-class/Claude) làm tham chiếu "ceiling" — trong 2026 gần như được kỳ vọng vì các so sánh 2023–2025 đã phổ biến. Nếu không có tài nguyên, phải giải thích rõ và giảm claim ("regime of small, local, auditable models").
- Orthogonal-subspace head có thể bị coi là biến thể của prototype/subspace classifier + concept-erasure; cần ablation so với INLP/LEACE-style projection và với prototype classifier.
- "Born-rule head" không novel: phải cite Guidotti & Ferrara (2022) và Jafari et al. (2026) và nêu khác biệt.

### Gaps
- Chưa xác minh bằng nguồn: Sordoni et al. 2013; Zhang CNM/QPDN; Li et al.; Wang & Busemeyer 2013 gốc; Jacovi & Goldberg 2020; PRCBERT/NoRBERT số liệu F1 đầy đủ; paper SetFit gốc (Tunstall 2022). Cần search riêng.
- Không tìm thấy LLM-based SetFit-for-NFR paper nào (phát biểu "không thấy" ≠ "không tồn tại").

## 5. Quantum cognition / order effects trong LLM; position bias; human-subject requirements (Direction B)

### Takeaway
Giải thích "position bias" cho order effects ở LLM *phù hợp* với literature LLM-judge (position bias là hiện tượng đã được ghi nhận, không phải ngẫu nhiên, phụ thuộc judge/task) và đồng thời *cạnh tranh* với diễn giải quantum: một order effect ở LLM không tự động chứng minh cấu trúc quantum. Đã có literature trực tiếp kiểm định QQ equality trên LLM (Kang 2026) → Direction B không còn mới nếu không có điểm khác. LLM-only không đủ nếu claim về cognition người.

### Cited Findings
- Shi et al., "Judging the Judges": position bias không do ngẫu nhiên, thay đổi theo judge/task; đề xuất repetition stability, position consistency, preference fairness; 15 judge — [arXiv 2406.07791](https://arxiv.org/abs/2406.07791v9)
- Kang 2026 (preprint): dùng QQ equality để audit question-order effects trong LLM, có "saturation caveat" — [arXiv 2607.17219](https://arxiv.org/pdf/2607.17219)
- "Fragile Preferences": primacy bias khi option chất lượng cao, thiên về option sau khi chất lượng thấp; positional effects có thể gây preference reversal thật — [arXiv 2506.14092](https://arxiv.org/html/2506.14092v2)
- Order effect / prompt sensitivity — [arXiv 2502.04134](https://arxiv.org/html/2502.04134v2); context effects trong similarity judgements của LLM — [arXiv 2408.10711](https://arxiv.org/pdf/2408.10711)
- Bias in the Loop: audit LLM-as-judge cho SE (test hoán đổi vị trí) — [arXiv 2604.16790](https://arxiv.org/pdf/2604.16790)
- QQ equality (Wang & Busemeyer 2013; Wang et al. PNAS 2014): kiểm trên 70 khảo sát quốc gia Mỹ (651–3,006 người/khảo sát) + 2 lab experiments; QQ equality đúng trong cả 72 — [Busemeyer pdf](https://jbusemey.pages.iu.edu/quantum/QuestOrdEff.pdf); [arXiv 1501.04901](https://arxiv.org/pdf/1501.04901); [OSU news](https://news.osu.edu/quantum-theory-reveals-puzzling-pattern-in-how-people-respond-to-some-surveys/)

### Inferences
- Nhất quán: ghi nhận order effect ở LLM + giải thích bằng position bias là chuẩn mực; nhưng để tuyên bố "quantum-like", phải (i) test QQ equality/parameter-free prediction, (ii) kiểm soát position bias bằng counterbalancing/permutation, repetition stability, nhiều temperature/seed, (iii) loại trừ nguyên nhân tầm thường (token prior, saturation). Không làm vậy → reviewer bảo effect chỉ là position bias.
- **Mâu thuẫn tiềm tàng giữa 3 hướng**: nếu Direction A (head) tuyên bố "quantum structure hữu ích" mà kết quả ≈ LR, và Direction B giải thích order effect bằng position bias (non-quantum), thì narrative "quantum-inspired" mất nhất quán; cần nêu thẳng "quantum-inspired" chỉ là công cụ toán (subspace/projector), không claim cơ chế quantum cognition. Direction C (nếu là explainability) phải tránh dùng deletion metric bị OOD mà vẫn claim faithful.
- Human subjects: nếu proposal hứa 20–30 sinh viên mà thực tế chỉ LLM → phải nêu như deviation; bài LLM-only nên đổi tên "LLMs as simulated participants", không claim về người. 20–30 người rất thấp so với survey QQ (hàng trăm–nghìn) → power thấp cho order effect; nếu làm study người cần IRB/ethics approval (hoặc exemption có văn bản), informed consent, ẩn danh, power analysis/preregistration (OSF). Tôi không tìm thấy chuẩn sample size chính thức cho quantum-order-effect studies ngoài các số liệu trên.

### Gaps
- Chưa xác minh chuẩn IRB cụ thể của trường/nước tác giả; chưa có nguồn về sample size tối thiểu chuẩn cho lab order-effect experiments ngoài survey data.
- Kang 2026 và các preprint 2026 chưa peer-reviewed; chưa mở full text.

## 6. Việc cần làm (tóm tắt đề xuất cải thiện, rút từ trên)
1. Thêm baselines: LR/linear-probe, SetFit, fine-tuned (NoRBERT-style), zero/few-shot Qwen/Llama cùng cỡ + 1 LLM lớn tham chiếu.
2. Thêm dataset (≥3–4) + nhiều backbone; ≥30 random support draws; paired tests, CI, effect size.
3. Reframe: characterization/negative result (có thể registered-report style), nêu insight vì sao ≈ LR và khi nào subspace head có lợi.
4. Cite & phân biệt Born rule (Guidotti & Ferrara 2022; Jafari 2026), INLP/LEACE, prototype classifiers.
5. Direction B: hoặc bổ sung study người có IRB, hoặc reframe thành LLM-only + kiểm soát position bias + QQ test; cite Kang 2026.
6. Bảng "what's new vs conference" (≥30–40%), cite conference version, similarity check.
7. Reproducibility artifact, threats to validity, AI-use disclosure, ethics statement.
8. Chọn journal sau khi tự kiểm quartile 2025 trên Scimago/JCR.
