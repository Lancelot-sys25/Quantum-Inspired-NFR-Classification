# Bản thảo bài tạp chí (draft v0.4, 20/12/2026)

- `main.tex` – bản thảo tiếng Anh; `references.bib`; hình `fig_subsense_reg.pdf`.
- Biên dịch: pdfLaTeX → BibTeX → pdfLaTeX ×2 (đã biên dịch thử v0.4: 23 trang, không lỗi, không cảnh báo BibTeX).
- Trước khi nộp: chuyển sang template EAI Endorsed Transactions. Mọi số liệu lấy từ:
  - Hướng A: `reports/ext_a/rerun/` (chạy lại trên CPU, `scripts/ext_a_rerun.sh`; SetFit few-shot lấy lại từ lần chạy GPU,
    file `nice_fewshot_setfit_from_gpu_run_folds.csv`, đã kiểm tra trùng split). ERASER hướng A lấy từ lần chạy gốc.
  - Hướng B: `reports/ext_b/` và `reports/ext_b/robustness/` (`scripts/ext_b_robustness.py`);
    chạy lại phản hồi lỗi parse: `experiments/direction_b/llm_responses_rerun.csv` (phi4-mini đủ, mistral dở dang).
  - Hướng C: `reports/ext_c/rerun/` (3 seed × 5 fold, CPU; `scripts/ext_c_summarise.py`).
    Kết quả ISO và Qwen 1.5B là lần chạy GPU một seed cũ (`reports/ext_c/iso_sub`, `reports/ext_c/qwen15`).

## Việc còn lại

Bản thảo không còn chỗ đỏ [TODO]. Các mặc định đã chọn (18/12/2026), sửa lại nếu không đúng:
- Không có khảo sát sinh viên: Hướng B chỉ dùng LLM, khảo sát người để hướng phát triển.
- Không có tài trợ; không cần duyệt đạo đức (không có người tham gia).
- Không dùng Zenodo, chỉ link GitHub.
- Tuyên bố nội dung mới: mọi phần trừ phần tóm tắt mô hình FISAT là mới (kiểm tra tỷ lệ tạp chí yêu cầu).

Cần bổ sung khi có: trang/DOI bài FISAT; tên tác giả bài IST 2026 đi kèm bộ ISO.
Kiểm tra lại toàn bộ trang/tập/DOI trong `references.bib`, rồi chuyển sang template EAI.
