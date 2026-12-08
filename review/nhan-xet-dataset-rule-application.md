# Nhận xét bộ dữ liệu Rule Application

`input/rule_application_latest.jsonl` có **570 mẫu**. Đáp án văn bản bám sát phần Nhận định của Tòa và rubric có liên kết với từng Issue. Điểm cần sửa trước khi chấm là **chất lượng bộ luật giao cho mô hình**. Có trường hợp `context_text` chép đúng một Điều nhưng thuộc sai văn bản, sai phiên bản hoặc không liên quan đến Issue. Những mẫu đó có thể phạt mô hình vì không tái tạo được lập luận của bản án từ đầu vào đã cho.

## Kết quả đối chiếu

| Kiểm tra | Kết quả |
| --- | ---: |
| ID duy nhất, nối được với bản án | 570/570 |
| `category` khớp loại vụ án trong kho bản án | 563/570 |
| Facts truy được về phần tình tiết nguồn | 527 khớp sau chuẩn hóa, 43 khớp ít nhất 90% đoạn kiểm tra theo thứ tự |
| `expected_answer` khớp phần Nhận định sau chuẩn hóa | 570/570, gồm 8 mẫu cần ghép phần Nhận định qua tiểu mục “Xét thấy” |
| Issue đầu vào và rubric khớp nội dung và thứ tự | 570/570 mẫu, gồm 1.245 Issue và 3.436 tiêu chí |
| `citation_str` giữ nguyên trích dẫn Rule Recall ở cùng vị trí | 9.791/10.048 lượt |
| `citation_str` rỗng kiểu `null` | 257 lượt thuộc 219 mẫu |
| `context_text` khớp nội dung ứng viên trong kho luật | 7.182/10.048 lượt, gồm 6.776 khớp trực tiếp và 406 khớp ít nhất 90% đoạn kiểm tra theo thứ tự |

Đối chiếu `context_text` giới hạn ở các bản ghi ứng viên đã xác định theo nhãn Rule Recall của cùng vụ, có tính đến bản ghi sửa đổi khi tìm được. Có **2.855 lượt** chưa khớp đoạn văn theo phương pháp này và **11 lượt** không có ứng viên có toàn văn. Nhóm này cần rà lại nguồn, phiên bản và cách cắt trích đoạn. Tỷ lệ khớp văn bản đo khả năng truy vết. Tính phù hợp pháp lý phải kiểm tra theo Issue, bối cảnh và thời điểm. [Kho bản án](https://huggingface.co/datasets/tmquan/cbba-toaan-gov-vn) · [Kho luật](https://huggingface.co/datasets/Hiepppp/vietnamese-legal-corpus)

Bảy mẫu lệch `category` so với kho bản án và bộ Rule Recall gồm `1433613`, `156644`, `479741`, `807195`, `1391535`, `2000599` và `1335647`. Ví dụ, mẫu `1433613` được gắn `Marriage & Family` trong Application, trong khi nguồn là bản án hình sự số `41/2023/HS-ST`. Cần chốt `category` đại diện cho loại bản án hay chủ đề Issue trước khi dùng trường này để tính điểm theo nhóm. [PDF 1433613](https://congbobanan.toaan.gov.vn/3ta1433613t1cvn/)

## Trường hợp cần rà soát

| Mẫu | Bằng chứng và đề nghị xử lý |
| --- | --- |
| `174977`, dòng 2 | Input có **khoản 2 Điều 27 Bộ luật Dân sự 2005**, kèm văn bản về quyền thay đổi họ, tên. PDF viện dẫn **khoản 2 Điều 27 của Pháp lệnh án phí, lệ phí Tòa án**. Cần sửa văn bản đích và lấy lại trích đoạn từ bản ghi phù hợp. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta174977t1cvn/) |
| `2118169`, dòng 50 và `2165183`, dòng 77 | Input cung cấp Điều 17 và Điều 50 của **Bộ luật Lao động 2019**. Phần Nhận định và Quyết định của hai bản án đều dẫn hai Điều này của **Bộ luật Lao động 2012**. Cần đồng bộ lại Rule Recall, trích đoạn đầu vào và những tiêu chí rubric phụ thuộc vào phiên bản. [PDF 2118169](https://congbobanan.toaan.gov.vn/3ta2118169t1cvn/) · [PDF 2165183](https://congbobanan.toaan.gov.vn/3ta2165183t1cvn/) |
| `102416`, dòng 327 | Input đưa **khoản 1 Điều 194 Bộ luật Hình sự 2015** với nội dung về sản xuất, buôn bán thuốc giả. Bản án đối chiếu Điều 194 của **Bộ luật Hình sự 1999** với Điều 249 của **Bộ luật Hình sự 2015** để lựa chọn điều luật. Sửa trích đoạn Điều 194 và giữ vai trò của cả hai văn bản trong rubric. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta102416t1cvn/) |
| `1851171`, dòng 33 | Input về tranh chấp hụi cung cấp **Điều 271 Bộ luật Dân sự 2015** về quyền bề mặt, theo số Điều xuất hiện trong PDF. Điều 471 mới quy định về họ, hụi, biêu, phường. Cần phân xử viện dẫn của nguồn trước khi chọn điều luật để mô hình áp dụng. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta1851171t1cvn/) · [Bộ luật Dân sự 2015](https://vanban.chinhphu.vn/?docid=183188&pageid=27160) |

## Đề nghị cho vòng rà soát tiếp theo

1. **Gắn nguồn và phiên bản cho từng Rule.** Lưu ID văn bản trong corpus, số hiệu, Điều/Khoản/Điểm và đoạn được cấp cho mô hình. Với văn bản lấy từ nguồn khác, lưu đường dẫn và phiên bản. Xem lại `1989838`, nơi 11 Rule đầu vào vẫn mang nhãn “sửa đổi, bổ sung 2029” đã được phát hiện ở Rule Recall. [PDF 1989838](https://congbobanan.toaan.gov.vn/3ta1989838t1cvn/)
2. **Kiểm soát độ dài ngữ cảnh trước khi chấm.** Có 40 mẫu mà tổng `context_text` vượt 100.000 ký tự. Riêng `1417293`, một mục có `citation_str = null` chứa 519.204 ký tự. Đề nghị trích Điều liên quan và các điều khoản dẫn chiếu cần thiết, rồi đo độ dài bằng tokenizer của mô hình để kiểm tra phần đầu vào thực sự được gửi.
3. **Chấm cách nối Rule với Facts theo từng Issue.** Rubric nên chỉ rõ dữ kiện nào thỏa điều kiện nào, ngoại lệ nào cần xét và hệ quả pháp lý nào phải giải thích. Chẳng hạn, tại `1925289`, tiêu chí `I1_C3` về hệ quả thuận tình ly hôn nên gắn điểm với cách suy ra hệ quả từ điều kiện của Điều 55. Kết quả tuyên xử có thể được chấm riêng ở Conclusion. [PDF 1925289](https://congbobanan.toaan.gov.vn/3ta1925289t1cvn/)
4. **Tách hai chế độ đánh giá khi báo cáo.** Với Application riêng lẻ, cấp Rules đã được thẩm định để đo lập luận. Với pipeline đầy đủ, cấp Rules do bước retrieval trả về và báo cáo thêm lỗi thiếu hoặc sai căn cứ từ bước trước.
