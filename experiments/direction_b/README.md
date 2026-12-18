# Hướng B – Thí nghiệm thứ tự câu hỏi và nhãn kết hợp

## Tệp trong thư mục

| Tệp | Nội dung |
|---|---|
| `items.csv` | 120 requirement lấy từ NICE, 5 cặp nhãn hay nhầm, 24 câu/cặp; cột `gold_*` là nhãn gốc |
| `form_1.csv`, `form_2.csv`, `form_3.csv` | 3 phiếu (Latin square): mỗi requirement xuất hiện đúng 1 lần/phiếu, ở 1 trong 3 điều kiện `AB`, `BA`, `CONJ` |
| `llm_responses_pilot.csv` | Câu trả lời chạy thử của 2 LLM (30 câu × 3 lần lấy mẫu) |

Tạo lại tất cả: `python scripts/ext_b_make_items.py` (seed 2026, kết quả cố định).

## Ba điều kiện

* **AB**: "Does this requirement concern A?" (Yes/No) → rồi "… concern B?" (Yes/No)
* **BA**: giống AB nhưng hỏi B trước.
* **CONJ**: chấm 0–100 cho A, cho B và cho "BOTH A AND B" (thứ tự ngẫu nhiên).

Mỗi câu hỏi phải hiện **lần lượt**, không cho quay lại sửa câu trước (Google Forms: mỗi câu một "section"; hoặc dùng LimeSurvey/PsychoPy).

## Thu dữ liệu sinh viên

1. Chia 24–30 sinh viên vào 3 phiếu (8–10 người/phiếu), ngẫu nhiên.
2. Trước khi làm: 1 trang hướng dẫn ngắn với định nghĩa 9 nhãn (lấy từ `src/quantum_re_nfr/iso25010.py`) và 3 câu ví dụ không nằm trong 120 câu.
3. Phiếu đồng ý tham gia (ẩn danh, được rút lui); hỏi khoa/trường xem có cần duyệt đạo đức không – tạp chí có thể yêu cầu ghi rõ trong bài.
4. Xuất kết quả về một CSV dạng dài với các cột:

```
participant,source,item_id,pair,condition,step,asks,value
S01,human,B026,operability|maintainability,BA,1,maintainability,1
S01,human,B026,operability|maintainability,BA,2,operability,0
S01,human,B030,operability|maintainability,CONJ,1,operability&maintainability,70
```

`value`: 1/0 cho Yes/No, 0–100 cho câu chấm điểm. Các cột `pair`, `condition`, `step`, `asks` chép từ `form_k.csv`.

## LLM

```powershell
python scripts/ext_b_llm_survey.py --models qwen2.5:3b llama3.2:3b gemma3:4b phi4-mini mistral:7b qwen2.5:7b --samples 10
```

Kết quả nối thêm vào `llm_responses.csv` (chạy lại sẽ bỏ qua phần đã có).

## Phân tích

```powershell
python scripts/ext_b_analysis.py experiments/direction_b/human_responses.csv experiments/direction_b/llm_responses.csv
```

Ra `reports/ext_b/`: hiệu ứng thứ tự + kiểm định QQ (Wang & Busemeyer 2013), so sánh mô hình classical / quantum 2-D / saturated (AIC, BIC), tỉ lệ ngụy biện kết hợp.
