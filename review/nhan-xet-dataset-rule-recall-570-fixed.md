# Nhận xét vòng 2 về bộ dữ liệu Rule Recall

**Bản fixed tốt hơn về khả năng truy vết và đã sửa một số lỗi phiên bản quan trọng. Tôi chưa đề nghị dùng bản này để chấm chính thức.** Vẫn còn căn cứ Tòa viện dẫn bị bỏ khỏi ground truth, nhãn giữ nguyên lỗi viện dẫn của bản án và cách ghi tương đương mà bộ chấm hiện tính sai.

Đã kiểm tra toàn bộ [bản fixed](../input/rule_recall_570_fixed.jsonl) và đối chiếu theo ID với [bản trước](../input/legal_statutes_retrieval.jsonl), [kho bản án](https://huggingface.co/datasets/tmquan/cbba-toaan-gov-vn) và [kho luật](https://huggingface.co/datasets/Hiepppp/vietnamese-legal-corpus). Các tỷ lệ so sánh bên dưới dùng **cùng 570 bản án**.

## Bản fixed đã thay đổi gì

| Hạng mục | Bản trước trên cùng 570 mẫu | Bản fixed |
| --- | ---: | ---: |
| Lượt nhãn trong `expected_answer` | 10.048 | 9.014 |
| Mục được bộ chấm tính sau chuẩn hóa và gộp trùng | 9.156 | 9.014 |
| Nhãn bộ chấm không nhận dạng được số Điều | 257 | 39 |
| Nhãn tìm được toàn văn văn bản hoặc Điều tương ứng trong kho luật | 10.035/10.048 (99,87%) | 8.928/9.014 (99,05%) |

- **570/570 ID** nối được với bản án và khớp loại vụ án. Cả 570 câu hỏi được giữ nguyên. Bản fixed bỏ 30/600 mẫu, trong đó có 19 mẫu hành chính, khiến nhóm hành chính giảm từ 28 xuống 9 mẫu. Cần ghi rõ thay đổi này khi so điểm với lần chạy trên bộ 600 mẫu.
- **Toàn bộ 9.014 đoạn `evidence`** tìm được trong bản án nguồn sau chuẩn hóa. Có 8.999 đoạn khớp khi chỉ chuẩn hóa khoảng trắng. Tất cả nhãn đều có đúng một mục bằng chứng theo đúng thứ tự.
- **7.336/9.014 nhãn** vừa có đoạn bằng chứng cho thấy liên kết với văn bản và Điều được gắn, hoặc với văn bản đối với nhãn cấp văn bản, vừa tìm được nội dung trong kho luật theo kiểm tra tự động. Có 4.926 đoạn nối được Điều với tên luật nhưng không ghi rõ năm. Một số đoạn chỉ trích số Điều hoặc phải đọc câu liền kề mới xác định được văn bản. Vì vậy, tỷ lệ tìm thấy đoạn trích và tỷ lệ xác nhận nhãn đo hai việc khác nhau.
- **86 lượt nhãn thuộc 22 mẫu** chưa đối chiếu được nội dung theo nhãn hiện tại. Trong đó có 75 lượt chưa định danh được văn bản theo cách ghi của nhãn, 9 lượt trỏ tới bản ghi có `full_content` rỗng, 1 lượt chưa phân giải được quyết định địa phương và 1 lượt đã tìm được văn bản nhưng chưa thấy Điều được nêu. Đây là số liệu đối chiếu nội dung. Thứ hạng truy hồi FAISS và phiên bản có hiệu lực tại từng thời điểm cần được đánh giá riêng.

## Các bản sửa đã xác minh

| Mẫu | Thay đổi |
| --- | --- |
| `2118169`, `2165183` | Đã đổi Điều 17 và Điều 50 từ Bộ luật Lao động 2019 sang **Bộ luật Lao động 2012**, khớp cả phần Nhận định và Quyết định. [PDF 2118169](https://congbobanan.toaan.gov.vn/3ta2118169t1cvn/) · [PDF 2165183](https://congbobanan.toaan.gov.vn/3ta2165183t1cvn/) |
| `102416` | Đã sửa **Điều 194 Bộ luật Hình sự 1999**. Tòa dùng Điều này để đối chiếu với Điều 249 Bộ luật Hình sự 2015. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta102416t1cvn/) |
| `1989838` | Đã bỏ hậu tố “sửa đổi, bổ sung 2029” khỏi 11 Điều của Bộ luật Lao động. Điều 1 cũng đã được chuyển từ bộ luật gốc sang **Luật sửa đổi năm 2025**. Đoạn bằng chứng của Điều 36 vẫn ghi “2029” đúng như PDF. Nên lưu riêng lý do chuẩn hóa thành 2019. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta1989838t1cvn/) |
| `174977` | Đã thay Điều 27 Bộ luật Dân sự 2005 về quyền thay đổi họ, tên bằng **Điều 27 của Pháp lệnh án phí, lệ phí Tòa án**, đúng văn bản nguồn. Nên thêm số hiệu `10/2009/UBTVQH12` khi chuẩn hóa. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta174977t1cvn/) |

## Việc cần xử lý trước khi chấm

1. **Rà các căn cứ bị bỏ khi chuẩn hóa về cấp Điều.** Ở `102416`, Tòa viện dẫn **Nghị quyết 41/2017/QH14** để áp dụng quy định hình sự có lợi và **Nghị quyết 326/2016/UBTVQH14** trong phần án phí. Cả hai có ở bản cũ và đều vắng ở bản fixed. Ở `1989838`, Nghị quyết 326 cũng có trong phần Quyết định và bị bỏ. Bộ chấm hiện tính các nghị quyết này là đáp án sai nếu mô hình nộp thêm. Kiểm tra tự động tìm được **152 lượt** nhãn cấp văn bản trong bản cũ có dấu vết ở phần Nhận định hoặc Quyết định và không còn văn bản tương ứng trong bản fixed, trên **146 mẫu**. Cần phân xử từng nhóm theo phạm vi chấm. Bản fixed vẫn giữ 39 nhãn mà bộ chấm không nhận dạng được số Điều, nên quy tắc xử lý cần nhất quán. [PDF 102416](https://congbobanan.toaan.gov.vn/3ta102416t1cvn/) · [PDF 1989838](https://congbobanan.toaan.gov.vn/3ta1989838t1cvn/)
2. **Lưu riêng viện dẫn nguyên văn và căn cứ dùng để chấm.** Mẫu `1851171` vẫn chép Điều 271 từ bản án tranh chấp hụi. Điều 271 quy định quyền bề mặt, còn Điều 471 quy định về họ, hụi, biêu, phường. Mẫu `1552755` giữ 5 nhãn “Luật Nhà ở 2015” theo cách ghi trong bản án. Văn bản tương ứng cần đối chiếu theo số hiệu `65/2014/QH13`, ban hành năm 2014 và có hiệu lực từ 01/07/2015. Với các trường hợp này, lưu cả đoạn trích, số hiệu chuẩn và lý do người rà soát chọn nhãn chấm. [PDF 1851171](https://congbobanan.toaan.gov.vn/3ta1851171t1cvn/) · [Bộ luật Dân sự 2015](https://vanban.chinhphu.vn/?docid=183188&pageid=27160) · [PDF 1552755](https://congbobanan.toaan.gov.vn/3ta1552755t1cvn/) · [Luật Nhà ở 65/2014/QH13](https://vanban.chinhphu.vn/default.aspx?docid=178134&pageid=27160)
3. **Chuẩn hóa bộ chấm theo số hiệu, phiên bản và đơn vị trích dẫn.** Có **41 lượt nhãn** lặp năm ngoài số hiệu. Kiểm tra trực tiếp cho thấy `Điều 4 Thông tư 39/2016/TT-NHNN` nhận điểm 0 khi gold có thêm hậu tố `2016`. Tương tự, `Điều 27 Pháp lệnh 10/2009/UBTVQH12` nhận điểm 0 trước nhãn Pháp lệnh ghi theo tên ở mẫu `174977`. Mẫu `1480890` còn có nhãn ở cấp tiểu mục QCVN, trong khi bộ chấm chỉ phân tích số Điều. Đề nghị dùng khóa chuẩn gồm số hiệu, phiên bản và định danh Điều hoặc tiểu mục, sau đó kiểm thử các cách ghi tương đương trước khi chạy.
4. **Xử lý khoảng trống trong kho luật.** Ví dụ, mẫu `1836185` có 4 nhãn Luật Đất đai 2024, trong khi bản ghi `177815` có số hiệu nhưng `full_content` rỗng. Các nhãn “Luật Thi hành án dân sự 2014” hoặc “2015” cũng cần được phân biệt với Luật gốc `26/2008/QH12` và Luật sửa đổi `64/2014/QH13`. Đề nghị gắn ID bản ghi chứa nội dung cho từng nhãn. Nếu văn bản vẫn thiếu toàn văn, ghi riêng trong báo cáo độ phủ và quy định rõ cách xử lý khi tính điểm. [PDF 1836185](https://congbobanan.toaan.gov.vn/3ta1836185t1cvn/) · [Luật Đất đai 31/2024/QH15](https://vanban.chinhphu.vn/?docid=211189&pageid=27160) · [Luật sửa đổi 64/2014/QH13](https://vanban.chinhphu.vn/default.aspx?docid=178133&pageid=27160)

Nếu benchmark đo **tìm lại căn cứ Tòa viện dẫn**, hãy ghi rõ cách xử lý văn bản có số hiệu nhưng bản án không nêu Điều và phân biệt viện dẫn của Tòa với viện dẫn của các bên. Nếu benchmark đo **tìm quy tắc áp dụng từ Facts và Issues**, hãy ghi lý do cho căn cứ bổ sung hoặc hiệu đính và kiểm tra khả năng truy hồi từ kho. Trong chế độ thứ hai, cần lưu ý **63 mẫu** đã nêu ít nhất một cặp Điều và văn bản trùng gold trong Facts theo kiểm tra tự động.

Rule Application và Rule Conclusion đang dùng cùng 570 ID. Nếu đánh giá cả pipeline, cần đồng bộ Rules đầu vào ở hai bước đó. Ví dụ, bộ Application hiện vẫn cấp Điều 17 Bộ luật Lao động 2019 ở `2118169` và Điều 194 Bộ luật Hình sự 2015 ở `102416`.

Các bảng đi kèm gồm [danh sách ưu tiên](../output/rule_recall_570_fixed_audit/review_queue.csv), [văn bản bị bỏ so với bản trước](../output/rule_recall_570_fixed_audit/old_numbered_documents_not_in_fixed.csv), [đối chiếu từng nhãn](../output/rule_recall_570_fixed_audit/labels.csv), [đối chiếu từng mẫu](../output/rule_recall_570_fixed_audit/cases.csv) và [tổng hợp số liệu](../output/rule_recall_570_fixed_audit/summary.json). Các cờ tự động dùng để ưu tiên đọc lại. Ví dụ, PDF của `230799` và `134282` đều xác nhận bản án năm 2018, trong khi trường ngày của kho bản án dùng nhầm mốc năm 2015 từ phần tiền án.
