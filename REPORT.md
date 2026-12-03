# Báo cáo Day 19 · Active Learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`, sử dụng thống nhất trong Baseline và các vòng Round 0–3.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test, gồm 75 box `car`, 9 box `truck` và 7 box `pedestrian`, tổng cộng 91 box Ground Truth.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh `python tools/al.py init --seed 42` để chọn 20 ảnh từ pool. Công cụ phân bố ảnh giữa các đoạn ghi hình và hạn chế chọn những ảnh quá gần nhau. Seed 42 được sử dụng để bảo đảm khả năng tái lập danh sách lựa chọn.
- **Quy ước tôi tự thêm khi gán nhãn:** Không bổ sung quy tắc phân loại riêng ngoài guideline của bài lab. Sử dụng Box Inspector để hỗ trợ kiểm tra chiều rộng, chiều cao và diện tích bounding box; công cụ này không thay thế việc đánh giá box có ôm sát vật thể và đúng class hay không.

**Cấu hình huấn luyện:**
- Framework: Ultralytics 8.4.215.
- Weight: YOLO26n (`yolo26n.pt`).
- Epochs: 50.
- Image size: 640.
- Batch size: 8.
- Optimizer: AdamW.
- Learning rate ban đầu: 0.001.
- Seed: 19.
- Deterministic: bật.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.731 | 0.796 | 0.857 | 0.825 | 0.936 | 0.448 | 0.810 |
| round0 | 20 | 0.741 | 0.846 | 0.846 | 0.846 | 0.954 | 0.518 | 0.751 |
| round1 | 35 | 0.734 | 0.828 | 0.901 | 0.863 | 0.941 | 0.518 | 0.745 |
| round2 | 50 | 0.737 | 0.814 | 0.868 | 0.840 | 0.961 | 0.478 | 0.774 |
| round3 | 65 | 0.753 | 0.835 | 0.890 | 0.862 | 0.957 | 0.469 | 0.833 |

AP50 đo chất lượng phát hiện của từng lớp tại ngưỡng IoU 0.50. mAP50 là trung bình AP50 của ba lớp trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 66 / 2 / 0 / 1 / 0 | d19_008.jpg, d19_015.jpg. Cần đối chiếu scores.csv và ảnh gốc để xác định nguyên nhân bất định cụ thể. |
| round2 | 15/15 | 36 / 0 / 0 / 2 / 4 | d19_012.jpg, d19_017.jpg. Model có dự đoán thừa và bỏ sót vật thể; chưa đủ bằng chứng để kết luận nguyên nhân riêng của từng ảnh. |
| round3 | 15/15 | 24 / 0 / 0 / 0 / 1 | d19_014.jpg, d19_016.jpg. Cần đối chiếu điểm uncertainty và ảnh gốc để xác định trường hợp model phân vân. |

Round 0 sử dụng 20 ảnh được lựa chọn bằng seed 42 và gán nhãn thủ công. Từ Round 1 đến Round 3, pipeline sử dụng điểm bất định của model để chọn ảnh chưa gán nhãn và tạo pre-label. Annotator kiểm tra, giữ lại, chỉnh sửa, bổ sung hoặc xóa box trước khi đưa dữ liệu vào vòng huấn luyện tiếp theo.

Thống kê chỉnh sửa cho thấy số box được giữ nguyên lần lượt là 66, 36 và 24 ở Round 1, Round 2 và Round 3. Round 2 có 2 box được bổ sung và 4 box bị xóa; Round 3 có 1 box bị xóa. Kết quả cho thấy pre-label cần được con người kiểm tra thay vì sử dụng trực tiếp làm nhãn chuẩn.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Round 3 đạt mAP50 = 0.753, tăng 0.022 so với baseline (0.731), tương đương 2.2 điểm phần trăm. AP50 car tăng từ 0.936 lên 0.957; truck tăng từ 0.448 lên 0.469; pedestrian tăng từ 0.810 lên 0.833. Kết quả cho thấy quá trình bổ sung dữ liệu qua Active Learning cải thiện chất lượng phát hiện tổng thể, mặc dù mức cải thiện giữa các class không đồng đều.

- **Lớp cải thiện nhiều nhất, lớp kém nhất và lý do:** Pedestrian có mức cải thiện AP50 lớn nhất so với baseline, tăng 0.023. Truck vẫn là lớp yếu nhất với AP50 = 0.469. Trong 9 box truck của bộ test, model phát hiện đúng 4, bỏ sót 5 và có 3 dự đoán nhầm. Đáng chú ý, tại các ảnh d19_212.jpg, d19_220.jpg và d19_272.jpg, model dự đoán car tại vị trí có truck Ground Truth, với IoU lần lượt khoảng 0.914, 0.935 và 0.922. Điều này cho thấy hạn chế trong khả năng phân biệt class car và truck, ngay cả khi vị trí bounding box tương đối chính xác.

- **Lỗi theo ID ảnh:**
  - **False Negative (FN):**
    - `d19_070.jpg`: một truck bị bỏ sót.
    - `d19_212.jpg`, `d19_220.jpg`: truck bị dự đoán nhầm thành car.
    - `d19_272.jpg`: hai truck không được phát hiện đúng theo class; một dự đoán truck có IoU dưới 0.5.
    - `d19_253.jpg`: một pedestrian bị bỏ sót.
    - `d19_266.jpg`: hai pedestrian và một car bị bỏ sót.
    - `d19_115.jpg`: một car bị bỏ sót.
  - **False Positive (FP):**
    - `d19_184.jpg`: có dự đoán thừa truck và car.
    - `d19_267.jpg`: có dự đoán truck không khớp Ground Truth.
    - `d19_272.jpg`: có các dự đoán thừa car và truck.
    - Các ảnh `d19_024.jpg`, `d19_042.jpg`, `d19_115.jpg`, `d19_145.jpg`, `d19_212.jpg`, `d19_214.jpg`, `d19_253.jpg` và `d19_280.jpg` cũng có dự đoán không khớp.
  - **Tổng hợp theo metrics.json:** car có 12 FP và 2 FN; truck có 3 FP và 5 FN; pedestrian có 1 FP và 3 FN.

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** Round 0 lựa chọn 20 ảnh bằng phương pháp khởi tạo với seed 42, phân bố theo các đoạn ghi hình. Round 1–3 lựa chọn ảnh dựa trên điểm bất định của model, tập trung vào những ảnh mà model chưa chắc chắn. Vì vậy, lựa chọn ban đầu dựa trên chiến lược khởi tạo, trong khi các vòng sau dựa trên kết quả dự đoán của model.

Kết quả không tăng tuyến tính qua từng vòng. mAP50 lần lượt là 0.741, 0.734, 0.737 và 0.753. Round 1 đạt F1 cao nhất 0.863, trong khi Round 3 đạt mAP50 cao nhất 0.753. Round 3 cải thiện AP50 pedestrian, nhưng truck vẫn là hạn chế chính. Điều này cho thấy bổ sung dữ liệu không bảo đảm mọi class và mọi chỉ số đều cải thiện đồng thời.

## 5. Giới hạn

- **Giới hạn của bộ test:** Bộ test gồm 30 ảnh từ ba đoạn ghi hình, tổng cộng 91 box thuộc ba class. Quy mô và phạm vi này còn hạn chế, chưa đại diện đầy đủ cho mọi điều kiện giao thông, góc quan sát, khoảng cách và mức độ che khuất. Việc sử dụng cùng bộ test cố định giúp so sánh các vòng nhất quán, nhưng chưa đủ để khẳng định khả năng tổng quát hóa trên dữ liệu giao thông mới.

- **Vòng dừng và hướng phát triển:** Dừng tại Round 3 theo cấu trúc pipeline của bài lab. Model đạt mAP50 = 0.753 trên bộ test cố định với 65 ảnh train. Nếu có thêm hai giờ, ưu tiên phân tích các trường hợp truck bị bỏ sót và nhận diện nhầm, kiểm tra phân bố class trong dữ liệu train, rà soát chất lượng pre-label và đánh giá thêm trên dữ liệu chưa sử dụng trong huấn luyện. Sau đó hoàn thiện báo cáo, kiểm tra tính toàn vẹn dữ liệu và chạy validator trước khi nộp bài.
