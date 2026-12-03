# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (giữ nguyên cấu hình cho mọi vòng so sánh: `epochs=50`, `imgsz=640`, `freeze=23`, `batch=8`, `optimizer="AdamW"`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp**: **30 ảnh** (trong đó 2 ảnh không có đối tượng đạt tiêu chí: `d19_139.jpg`, `d19_267.jpg`), tổng cộng **96 box** gồm `car`: **81**, `truck`: **6**, `pedestrian`: **9**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng lệnh `python tools/al.py init --seed 42` để lấy mẫu trải đều cả 7 đoạn ghi trong pool (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2), đồng thời đảm bảo hai ảnh cùng đoạn cách nhau ít nhất 3 giây nhằm tăng độ đa dạng bối cảnh ban đầu và tránh lặp các khung hình gần giống nhau.
- **Quy ước tôi tự thêm khi gán nhãn**: Áp dụng thống nhất [GUIDELINE.md](docs/GUIDELINE.md) cho cả test và train (ngưỡng chiều cao ≥ 16 px; bỏ xe buýt, xe máy, xe đạp, rơ-moóc, phản chiếu kính lái và capo xe ghi hình). Khi soát pre-label gặp hai box chồng khít khác lớp trên cùng một xe (ví dụ `d19_060.jpg` có cả box `car` và `truck` chồng khít với IoU > 0.90), tôi xóa box thừa và giữ một box theo đúng đặc điểm thùng xe (`truck`); với các xe ở xa hoặc bị che một phần sát ngưỡng 16 px, chỉ giữ khi nhìn rõ dáng xe và chiều cao đạt từ 16 px trở lên.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md` (đo trên cùng bộ test cố định 30 ảnh, `test_sha256`: `79528a23...`):

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.556 | 0.745 | 0.760 | 0.753 | 0.812 | 0.102 | 0.753 |
| round0 | 20 | 0.549 | 0.792 | 0.792 | 0.792 | 0.903 | 0.139 | 0.606 |
| round1 | 35 | 0.636 | 0.776 | 0.865 | 0.818 | 0.932 | 0.321 | 0.654 |
| round2 | 50 | 0.655 | 0.729 | 0.896 | 0.804 | 0.922 | 0.310 | 0.733 |
| round3 | 65 | 0.645 | 0.770 | 0.906 | 0.833 | 0.930 | 0.295 | 0.710 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 10 / 0 / 13 / 10 | `d19_167.jpg` (uncertainty `0.9082`) và `d19_060.jpg` (`0.8995`): cảnh nhiều xe đỗ/di chuyển chồng lấp ở cự ly trung bình–xa và model phân vân ranh giới giữa `car` với `truck` (trùng cả hai dự đoán lên cùng một xe ở `d19_060.jpg`). |
| round2 | 15 / 15 | 50 / 3 / 0 / 3 / 3 | `d19_101.jpg` (`0.7667`) và `d19_015.jpg` (`0.7037`): nhiều dự đoán có độ tin cậy lưng chừng quanh `0.5` ở xe xa hoặc bị cắt ở mép ảnh (`d19_101.jpg`), đồng thời xuất hiện 2 `pedestrian` đi sát nhau trên vỉa hè (`d19_015.jpg`) là lớp đang rất thiếu mẫu train. |
| round3 | 15 / 15 | 22 / 0 / 0 / 3 / 3 | `d19_265.jpg` (`0.5837`) và `d19_057.jpg`, `d19_069.jpg` (`0.5000`, 0 box): độ bất định toàn pool đã giảm mạnh; model phân vân nhẹ ở xe xa/bị che khuất và lấy thêm 2 ảnh có 0 dự đoán (mặc định nhận điểm bất định `0.5000`). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: So với `baseline` COCO chưa fine-tune (`mAP50 = 0.556`, `F1 = 0.753`), mô hình sau active learning tăng `mAP50` lên đỉnh **`0.655`** ở `round2` (+0.099) và đạt **`0.645`** ở `round3` (+0.089); **Recall** tăng đều qua mọi vòng từ `0.760` → `0.792` → `0.865` → `0.896` → **`0.906`**, kéo **F1** đạt đỉnh **`0.833`** ở `round3`. Theo từng lớp:
  - `car`: tăng mạnh ngay từ `round0` (`0.812` → `0.903`) và giữ ổn định ở mức `0.922–0.932` (`round3` đạt `0.930`, TP/FP/FN = 80/18/1).
  - `truck`: tăng gần gấp 3 lần từ `0.102` (baseline) lên `0.321` ở `round1` và `0.295` ở `round3` (+0.193), giảm FP từ 13 (baseline) xuống 3–7 ở các vòng sau.
  - `pedestrian`: tụt mạnh ở `round0` (`0.753` → `0.606`, `TP = 0`, `FN = 9` ở ngưỡng conf ≥ 0.25) do 20 ảnh vòng 0 chỉ có 2 box người nên đầu phát hiện bị quên đặc trưng lớp này; sau khi bổ sung thêm mẫu ở vòng 1 (2 box) và vòng 2 (5 box), `AP50 pedestrian` phục hồi lên `0.733` (`round2`) và `0.710` (`round3`), tiệm cận baseline COCO (`0.753`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**: Xét mức tăng tuyệt đối của AP50 so với baseline, **`truck`** cải thiện nhiều nhất (+0.193, từ `0.102` lên `0.295`, đỉnh `0.321` ở `round1`) nhờ thích nghi với quy ước tách `truck` khỏi `car`/xe buýt của bộ lab (baseline COCO tạo tới 13 FP trên `truck`). Tuy nhiên, **`truck`** cũng là lớp có điểm tuyệt đối **kém nhất** (`AP50 = 0.295`, 2 TP / 7 FP / 4 FN ở `round3`) vì số lượng mẫu train cực ít (chỉ 13 box `truck` trên 65 ảnh, so với 174 box `car`) và hình dạng phía sau/góc chéo của xe bán tải, van lớn dễ bị nhầm qua lại với `car`.
- **Lỗi theo ID ảnh** (đối chiếu `results/round3/test_predictions.csv` với `labels/test.xml`, ngưỡng conf ≥ 0.25):
  - **Ví dụ bỏ sót (FN)**: Ảnh `d19_214.jpg` bỏ sót `pedestrian` tại `[77, 151, 84, 168]` (kích thước khoảng 7×17 px, sát ngưỡng tối thiểu 16 px). *Giả thuyết*: đối tượng đứng xa, thân mảnh, tương phản nền thấp và lớp `pedestrian` mới chỉ có tổng cộng 9 box trong toàn bộ 65 ảnh train (riêng vòng 3 không thêm mẫu người nào). Ngoài ra ở `d19_042.jpg`, model cũng bỏ sót 2 `truck` tại `[22, 152, 75, 176]` và `[296, 140, 316, 161]` (chiếc gần bị gán nhầm sang `car` conf `0.77`).
  - **Ví dụ nhận nhầm (FP)**: Ảnh `d19_253.jpg` nhận nhầm `car` (conf `0.87`) tại `[170, 152, 228, 194]` cho một `truck` thật (`[171, 153, 229, 193]`), nhận nhầm `truck` (conf `0.68`) tại `[105, 129, 141, 171]` cho một `car` thật (`[103, 128, 141, 170]`), và phát sinh thêm 1 FP `pedestrian` (conf `0.36`) tại `[438, 122, 467, 187]`. *Giả thuyết*: mất cân bằng lớp rất lớn (`car` gấp hơn 13 lần `truck`) khiến model thiên vị gán `car` cho xe tải nhỏ nhìn từ phía sau, đồng thời dễ nhầm các xe SUV/van cao thành `truck`.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**: Vòng 0 lấy 20 ảnh rải đều 7 đoạn ghi nên có 4 ảnh trống và mật độ chỉ **2.10 box/ảnh** (42 box). Ở vòng 1 và vòng 2, active learning không chọn ảnh trống nào (`0/15` ảnh trống) mà tập trung vào các cảnh đông xe, chồng lấp, có `truck` hoặc `pedestrian` với mật độ **4.87 box/ảnh** (73 box) và **3.73 box/ảnh** (56 box). Đến vòng 3, khi các khung hình bất định nhất đã được gán hết, điểm bất định toàn pool giảm xuống quanh `0.50–0.58` nên model lấy thêm 3 ảnh trống (`1.67` box/ảnh). Đồng thời, khối lượng công sức sửa pre-label giảm nhanh qua từng vòng: từ 33 thao tác chỉnh/thêm/xóa ở vòng 1 xuống còn 9 ở vòng 2 và 6 ở vòng 3.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**: Số lượng nhãn test cho các lớp hiếm rất nhỏ (`truck`: 6 box, `pedestrian`: 9 box), nên chỉ cần 1–2 box thay đổi kết quả là AP50 biến động tới ~10–15 điểm %, khiến chênh lệch nhỏ giữa các vòng (như `round2` mAP50 `0.655` vs `round3` `0.645`) chưa chắc mang ý nghĩa thống kê. Hơn nữa, 30 ảnh chỉ nằm trong 3 đoạn ghi nên chưa đại diện hết cho các điều kiện ánh sáng, thời tiết, mật độ người đi bộ và góc nhìn xe tải đa dạng ngoài thực tế.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**: Tôi dừng sau **round3** (đã hoàn thành đủ 2 vòng bắt buộc và vòng 3 tự chọn với tổng 65 ảnh train) vì mô hình đã có dấu hiệu bão hòa trên tập test (mAP50 đạt đỉnh ở `round2`, F1 đạt đỉnh ở `round3`), độ bất định trên pool đã hạ về quanh `0.50` và vòng 3 không còn chọn thêm được mẫu `pedestrian` nào. Nếu có thêm hai giờ, tôi sẽ: (1) dùng chiến lược chọn mẫu cân bằng theo lớp (ưu tiên ảnh có dự đoán `truck`/`pedestrian` bất định cao) thay vì chỉ tính trung bình bất định toàn ảnh; (2) rà soát chuẩn hóa lại các trường hợp ranh giới giữa `car` (pickup/van) và `truck` trong 65 ảnh đã gán; (3) tách một tập validation riêng từ pool để thử nghiệm tinh chỉnh siêu tham số (mở khóa thêm tầng hoặc thử `yolo26s.pt`) mà không dùng tập test để chọn cấu hình.
