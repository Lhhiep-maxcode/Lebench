# Nhận xét bộ dữ liệu Rule Conclusion

`input/rule_conclusion_latest.jsonl` có **570 mẫu**, với đáp án văn bản truy được về phần Quyết định. Bộ dữ liệu hiện phù hợp để đánh giá khả năng **rút kết luận từ phần Nhận định có sẵn của Tòa**. Khi dùng cho benchmark IRAC, cần ghi rõ điều kiện đầu vào này và chốt phạm vi rubric. Một số tiêu chí bỏ sót nội dung Tòa đã tuyên hoặc yêu cầu mức chính xác chưa được định nghĩa.

## Kết quả đối chiếu

| Kiểm tra | Kết quả |
| --- | ---: |
| ID duy nhất, nối được với bản án | 570/570 |
| `category` khớp loại vụ án trong kho bản án | 563/570 |
| `expected_answer` khớp văn bản trong phần Quyết định sau khi bỏ khác biệt về định dạng | 570/570 |
| `input.application` trùng nguyên văn `expected_answer` của Rule Application cùng vụ | 570/570 |
| `input.issues` và `input.rules` trùng với đầu vào Rule Application cùng vụ | 570/570 |
| Tiêu chí rubric | 2.953, với ID tiêu chí duy nhất trong mỗi mẫu |
| Mẫu có ít nhất một trường `evidence` của rubric xuất hiện nguyên văn trong `input.application` sau chuẩn hóa | 83/570 mẫu, tương ứng 103 tiêu chí |

Đối chiếu dựa trên văn bản trích xuất của [kho bản án](https://huggingface.co/datasets/tmquan/cbba-toaan-gov-vn). Chỉ báo 83 mẫu dùng các đoạn `evidence` có ít nhất 40 ký tự sau chuẩn hóa. Một đoạn trùng có thể là kết luận đã nêu rõ, căn cứ hoặc tình tiết lặp lại. Cần đọc nội dung tiêu chí để phân biệt các trường hợp. Đầu vào luật dùng chung với Rule Application, nên các lỗi trích dẫn và phiên bản ở bước đó cũng ảnh hưởng đến bộ Conclusion.

## Trường hợp cần rà soát

| Mẫu | Bằng chứng và đề nghị xử lý |
| --- | --- |
| `1925289`, dòng 1 | `input.application` đã nói rõ Tòa công nhận thuận tình ly hôn, chính là kết quả ở tiêu chí **C1**. Phần Quyết định còn tuyên mỗi bên chịu 150.000 đồng án phí và xử lý khoản tạm ứng. Rubric chấm quyền kháng cáo nhưng bỏ phần án phí. Chốt xem mục tiêu là tóm lược kết quả chính hay bao phủ cả nội dung tuyên xử và áp dụng phạm vi đó cho các mẫu tương tự. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta1925289t1cvn/) |
| `174977`, dòng 2 | Phần Quyết định buộc bị đơn chịu **1.000.000 đồng** án phí và hoàn **615.000 đồng** tạm ứng cho nguyên đơn. Phần Nhận định chỉ nói bị đơn chịu án phí theo quy định, và rubric không có tiêu chí cho hai khoản này. Nếu chấm toàn bộ Quyết định, bổ sung căn cứ đầu vào cho các dữ kiện cụ thể cần tái tạo, nhất là khoản tạm ứng. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta174977t1cvn/) |
| `164810`, dòng 47 | Tiêu chí **C4** yêu cầu phạt tiền ở mức “gần mức 5.000.000 đồng”. PDF tuyên đúng **5.000.000 đồng**. Nếu bài kiểm tra yêu cầu tái tạo phán quyết đã tuyên, ghi mức tiền chính xác. Nếu đánh giá kết luận pháp lý độc lập, quy định rõ cách chấm mức tiền và căn cứ giải thích. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta164810t1cvn/) |

## Đề nghị cho vòng rà soát tiếp theo

1. **Ghi rõ mô hình nhận đầu vào nào.** Báo cáo riêng điểm Conclusion khi nhận phần Nhận định gốc và khi nhận lập luận do bước Application sinh ra. Chế độ thứ nhất đo khả năng rút kết luận với lập luận tham chiếu. Chế độ thứ hai cho thấy lỗi các bước trước ảnh hưởng thế nào đến kết quả cuối.
2. **Chọn phạm vi rubric theo mục tiêu.** Nếu chỉ chấm kết luận theo Issue, ánh xạ mỗi tiêu chí đến Issue tương ứng và ghi rõ cách xử lý các yêu cầu phụ. Nếu chấm toàn bộ phần Quyết định, quy định nhất quán việc bao phủ các nhóm như án phí, xử lý vật chứng, lãi chậm thi hành, quyền kháng cáo và các mốc thời gian.
3. **Kiểm tra khả năng trả lời của từng tiêu chí.** Đánh dấu kết luận nào suy ra được từ Facts, Issues, Rules và Application. Với chi tiết chỉ nằm trong phần Quyết định, cấp thêm dữ kiện cần thiết hoặc bỏ yêu cầu tái tạo chính xác ở chế độ suy luận. Khi chấm số tiền hoặc hình phạt đã tuyên, nêu rõ sai số được phép nếu có.
4. **Tách bằng chứng khỏi diễn giải trong rubric.** Gắn đoạn trích và vị trí trong phần Quyết định cho các tiêu chí trọng yếu. Đặt phần giải thích hoặc căn cứ pháp lý bổ sung ở trường riêng để người rà soát kiểm tra được mức độ trung thành với nguồn.

Bộ Conclusion dùng cùng 570 bản án với Rule Application. Hai bộ có cùng bảy trường hợp lệch `category` so với kho bản án và Rule Recall, gồm `1433613`, `156644`, `479741`, `807195`, `1391535`, `2000599` và `1335647`. Đề nghị dùng chung quy ước `category` khi báo cáo điểm theo lĩnh vực. Khi chia tập phát triển và tập kiểm thử, khóa theo ID bản án ở tất cả các bước IRAC.
