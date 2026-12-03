# Báo cáo Day 19 · Active Learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`, sử dụng cùng cấu hình khởi tạo cho các vòng huấn luyện.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test. Số lượng box Ground Truth theo từng lớp (`car`, `truck`, `pedestrian`): N/A (chưa có thống kê trực tiếp từ `labels/test.xml`; cần bổ sung bằng cách đếm nhãn thực tế).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh `python tools/al.py init --seed 42` để chọn 20 ảnh từ pool. Công cụ lựa chọn ảnh có tính đến việc phân bố giữa các đoạn ghi hình và tránh chọn các ảnh quá gần nhau. Sử dụng seed 42 để bảo đảm khả năng tái lập danh sách lựa chọn.
- **Quy ước tôi tự thêm khi gán nhãn:** Không bổ sung quy tắc phân loại riêng ngoài guideline của bài lab. Sử dụng Box Inspector để hỗ trợ kiểm tra chiều rộng, chiều cao và diện tích bounding box; đây là công cụ hỗ trợ kiểm tra, không thay thế tiêu chí đánh giá hình học và class theo guideline.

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
| round1 | 15/15 | 66 / 2 / 0 / 1 / 0 | d19_008.jpg, d19_015.jpg; cần kiểm tra trực quan các trường hợp có độ bất định cao. Chưa có bằng chứng đủ để xác định nguyên nhân cụ thể của từng ảnh. |
| round2 | 15/15 (cần đối chiếu lại trạng thái import) | N/A (chưa cung cấp `labels/round2.edits.json`) | d19_012.jpg, d19_017.jpg; chưa có phân tích trực quan để kết luận nguyên nhân model phân vân. |
| round3 | 15 ảnh được chọn (cần xác nhận số ảnh đã import) | N/A (chưa cung cấp `labels/round3.edits.json`) | d19_014.jpg, d19_016.jpg; chưa có phân tích trực quan để kết luận nguyên nhân model phân vân. |

Round 0 sử dụng 20 ảnh được lựa chọn ban đầu và gán nhãn thủ công. Các vòng tiếp theo sử dụng ảnh do pipeline lựa chọn dựa trên điểm bất định và pre-label do model tạo ra. Annotator kiểm tra, giữ lại, chỉnh sửa, bổ sung hoặc xóa các box trước khi đưa dữ liệu vào huấn luyện tiếp theo.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Model Round 3 đạt mAP50 = 0.753, tăng 0.022 so với baseline (0.731), tương đương tăng 2.2 điểm phần trăm. AP50 của car tăng từ 0.936 lên 0.957; truck tăng từ 0.448 lên 0.469; pedestrian tăng từ 0.810 lên 0.833.

- **Lớp cải thiện nhiều nhất và lớp kém nhất:** Pedestrian có mức cải thiện AP50 lớn nhất so với baseline, tăng 2.3 điểm phần trăm. Truck vẫn là lớp yếu nhất, với AP50 Round 3 đạt 0.469. Một nguyên nhân có thể là số lượng mẫu truck hạn chế và sự đa dạng về hình dạng, kích thước, góc quan sát và mức độ che khuất. Cần kiểm tra thêm dữ liệu thực tế để xác nhận giả thuyết này.

- **Lỗi theo ID ảnh:** N/A (chưa trích xuất và đối chiếu các trường hợp FN, FP cụ thể từ `test_predictions.csv` và `metrics.json`). Không tự đưa ra ID ảnh hoặc nguyên nhân lỗi khi chưa có bằng chứng.

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** Round 0 lựa chọn 20 ảnh bằng phương pháp khởi tạo có seed cố định và phân bố theo các đoạn ghi hình. Từ Round 1 đến Round 3, pipeline sử dụng điểm bất định của model để lựa chọn ảnh chưa gán nhãn. Vì vậy, các vòng sau tập trung vào những ảnh mà model đánh giá là có giá trị bổ sung thông tin. Cách lựa chọn này khác với lựa chọn ban đầu không dựa trên dự đoán của model.

Kết quả cho thấy mAP50 không tăng liên tục qua từng vòng. Round 0 đạt 0.741, Round 1 đạt 0.734, Round 2 đạt 0.737 và Round 3 đạt 0.753. Round 1 có F1 cao nhất (0.863), trong khi Round 3 có mAP50 cao nhất (0.753). Điều này cho thấy việc bổ sung dữ liệu có thể cải thiện một số khía cạnh nhưng không bảo đảm tất cả chỉ số đều tăng đồng thời.

## 5. Giới hạn

- **Giới hạn của bộ test:** Bộ test gồm 30 ảnh từ ba đoạn ghi hình nên phạm vi đánh giá còn hạn chế. Kết quả có thể chưa đại diện đầy đủ cho các điều kiện giao thông khác nhau, đặc biệt là những trường hợp truck hiếm, vật thể bị che khuất hoặc xuất hiện ở khoảng cách xa. Việc sử dụng cùng một bộ test cố định giúp so sánh các vòng nhất quán, nhưng không đủ để khẳng định khả năng tổng quát hóa trên dữ liệu giao thông mới.

- **Vòng dừng và hướng phát triển:** Dừng ở Round 3 theo cấu trúc pipeline của bài lab. Sau bốn mốc huấn luyện, model đạt mAP50 = 0.753 trên bộ test cố định. Nếu có thêm hai giờ, ưu tiên kiểm tra các trường hợp truck bị bỏ sót hoặc nhận diện sai, phân tích phân bố class trong tập train, rà soát chất lượng pre-label và đánh giá các trường hợp FN/FP. Sau đó hoàn thiện báo cáo, kiểm tra tính toàn vẹn dữ liệu và chạy validator trước khi nộp bài.
