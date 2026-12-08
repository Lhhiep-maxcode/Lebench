# Nhận xét bộ dữ liệu Issue Spotting

`input/issue_spotting_latest.jsonl` có **524 mẫu trắc nghiệm**, tất cả đều truy được về bản án nguồn. Cấu trúc đáp án nhất quán. Điểm cần xử lý trước khi chấm là **phạm vi các vấn đề được tính điểm**. Có mẫu mà Facts nêu một yêu cầu và bản án thực sự giải quyết yêu cầu đó, nhưng bộ phương án không cho phép thí sinh chọn vấn đề tương ứng.

## Kết quả đối chiếu

| Kiểm tra | Kết quả |
| --- | ---: |
| ID duy nhất, nối được với bản án và khớp loại vụ án | 524/524 |
| Nội dung Facts khớp phần tình tiết nguồn sau chuẩn hóa | 487 khớp trực tiếp, 37 khớp ít nhất 90% đoạn kiểm tra theo thứ tự |
| `answer` chỉ chứa mã phương án có thật, không trùng và khớp `num_correct` | 524/524 |
| Mẫu có một đáp án đúng | 176 |
| Mẫu có từ hai đến sáu đáp án đúng | 348 |
| Tập phương án đúng trùng tập Issue đầu vào của Rule Application sau chuẩn hóa văn bản | 474/524 |
| Số phương án đúng ít hơn số Issue đầu vào của Rule Application | 35/524 |

Đối chiếu nguồn dùng bản Markdown của [kho bản án](https://huggingface.co/datasets/tmquan/cbba-toaan-gov-vn), bỏ khác biệt về dấu câu và định dạng. So sánh giữa hai task dựa trên câu chữ. Các trường hợp khác cách diễn đạt hoặc khác mức độ chi tiết vẫn cần đọc theo ngữ nghĩa. Tập này có 144 mẫu hôn nhân và gia đình, 143 dân sự, 136 hình sự, 64 kinh doanh thương mại, 28 lao động và 9 hành chính. Khi báo cáo theo lĩnh vực, nên ghi kèm số mẫu để người đọc thấy quy mô của từng nhóm.

## Trường hợp cần rà soát

| Mẫu | Bằng chứng và đề nghị xử lý |
| --- | --- |
| `78036`, dòng 6 | Gold chỉ chọn **A** về hoàn trả tiền đặt cọc. Facts còn nêu việc nguyên đơn rút yêu cầu tính lãi chậm thanh toán. Phần Quyết định đình chỉ xét xử đối với yêu cầu này, và Rule Application cũng có Issue tương ứng. Bộ phương án hiện thiếu lựa chọn cho việc rút yêu cầu. Nếu phạm vi chấm gồm các yêu cầu mà Tòa đã xử lý, bổ sung phương án đúng. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta78036t1cvn/) |
| `420218`, dòng 135 và `1597005`, dòng 111 | Facts của cả hai mẫu đều mô tả nguyên đơn xin xét xử vắng mặt và bị đơn đã được tống đạt hợp lệ nhưng vắng mặt. Mẫu `1597005` tính vấn đề xét xử vắng mặt là đáp án đúng **A**. Mẫu `420218` chỉ tính ly hôn, nuôi con và cấp dưỡng, trong khi Rule Application của chính mẫu đó có thêm Issue về xét xử vắng mặt. Cần áp dụng cùng một tiêu chí cho Issue tố tụng ở các mẫu tương tự. [PDF 420218](https://congbobanan.toaan.gov.vn/3ta420218t1cvn/) · [PDF 1597005](https://congbobanan.toaan.gov.vn/3ta1597005t1cvn/) |
| `631915`, dòng 10 | Phương án **B** và **G** cùng hỏi cách xử lý yêu cầu lãi đã rút. Khác biệt nằm ở thời điểm rút, tại phiên tòa hay trước phiên tòa. Facts và PDF xác nhận rút tại phiên tòa, nên chọn **B** có căn cứ. Cặp này kiểm tra khả năng đọc đúng tình tiết. Khi xây bộ phương án, nên có thêm phương án sai vì nhầm vấn đề pháp lý ngay cả khi giữ nguyên tình tiết. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta631915t1cvn/) |

## Đề nghị cho vòng rà soát tiếp theo

1. **Chốt phạm vi Issue.** Ghi rõ khi nào tính vấn đề nội dung, tố tụng, yêu cầu đã rút và yêu cầu phụ. Với mỗi vấn đề được tính, lưu đoạn Facts làm căn cứ và, nếu hữu ích, vị trí Tòa đã xử lý trong bản án.
2. **Đọc lại 50 mẫu có tập phương án đúng khác tập Issue của Rule Application sau chuẩn hóa.** Phân biệt khác cách diễn đạt, gộp hoặc tách Issue có chủ đích, và bỏ sót Issue. Với bài đo riêng từng bước, có thể giữ một bộ Issue đã thẩm định cho Application. Với bài đo cả pipeline, dùng cùng danh mục Issue hoặc lưu ánh xạ giữa hai bước.
3. **Rà phương án nhiễu độc lập.** Với từng lựa chọn, ghi ngắn gọn vì sao đúng hoặc sai theo dữ kiện được cung cấp. Ưu tiên sửa phương án diễn đạt lại một Issue đúng, và kiểm tra các lựa chọn có đưa sẵn kết luận hoặc thêm tình tiết ngoài đề.
4. **Làm rõ đây là bài chọn nhiều.** Cả 524 mẫu dùng câu hỏi ở dạng số ít, trong khi 348 mẫu có từ hai đáp án đúng. Đề nghị dùng “Chọn tất cả các vấn đề pháp lý phù hợp”. Giữ `answer` và `num_correct` trong dữ liệu chấm, trừ khi số đáp án đúng là thông tin được chủ đích cung cấp trong giao thức đánh giá.

Toàn bộ 524 ID xuất hiện ở cả Rule Recall, Rule Application và Rule Conclusion. Nếu dùng các task này để chia tập phát triển và tập kiểm thử, hãy chia theo ID bản án để cùng một vụ không xuất hiện ở cả hai tập.
