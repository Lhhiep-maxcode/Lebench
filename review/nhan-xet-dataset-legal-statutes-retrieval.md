# Nhận xét bộ dữ liệu Legal Statutes Retrieval

Đã đối chiếu toàn bộ `legal_statutes_retrieval.jsonl` với hai kho dùng cho benchmark IRAC. Cả **600 mẫu** đều nối được với bản án nguồn và phần lớn nhãn có thể đối chiếu với kho luật. **Đề nghị rà soát và cập nhật ground truth trước khi dùng để chấm chính thức.** Một số nhãn sai phiên bản hoặc lặp lại lỗi viện dẫn trong bản án, có thể khiến hệ thống bị trừ điểm khi tìm đúng căn cứ.

## Kết quả kiểm tra

| Hạng mục | Kết quả |
| --- | ---: |
| ID và loại vụ án khớp với kho bản án | 600/600 mẫu |
| Tìm được nội dung văn bản hoặc Điều tương ứng trong kho luật, tính cả văn bản sửa đổi | 10.329/10.347 lượt nhãn (99,83%) |
| Có dấu vết viện dẫn trong bản án và tìm được nội dung tương ứng trong kho luật | 9.721/10.347 lượt nhãn (93,95%) |
| Chưa tìm được nội dung tương ứng trong kho luật | 18 lượt nhãn thuộc 12 mẫu |
| Chưa tìm được viện dẫn tương ứng hoặc có dấu hiệu lệch năm | 611 lượt nhãn thuộc 255 mẫu |

Nguồn đối chiếu là [kho bản án `tmquan/cbba-toaan-gov-vn`](https://huggingface.co/datasets/tmquan/cbba-toaan-gov-vn) và [kho luật `Hiepppp/vietnamese-legal-corpus`](https://huggingface.co/datasets/Hiepppp/vietnamese-legal-corpus). Việc so khớp chủ yếu chạy tự động trên văn bản trích xuất và các trường viện dẫn. Năm bản án được kiểm tra thêm bằng PDF gốc. Tỷ lệ trên đo độ phủ và khả năng truy vết. Việc xác nhận quy tắc thực sự được áp dụng, đúng phiên bản có hiệu lực và đầy đủ theo từng Issue cần người gắn nhãn đọc lại ngữ cảnh. Trong nhóm 611 lượt cần rà soát, 588 chưa tìm được liên kết tự động và 23 có dấu hiệu lệch năm.

## Các trường hợp cần xử lý

| Mẫu | Bằng chứng và đề nghị xử lý |
| --- | --- |
| `2118169`, `2165183` | Gold ghi **Điều 17 và Điều 50 Bộ luật Lao động 2019**. Phần Nhận định và Quyết định của cả hai bản án đều dẫn **Bộ luật Lao động 2012**. Rà lại phiên bản ở cả hai mẫu. [PDF 2118169](https://congbobanan.toaan.gov.vn/3ta2118169t1cvn/) · [PDF 2165183](https://congbobanan.toaan.gov.vn/3ta2165183t1cvn/) |
| `1989838` | Gold gắn “sửa đổi, bổ sung 2029” cho **11 Điều** của Bộ luật Lao động. Bản án năm 2025 có một chỗ ghi “2029” khi dẫn Điều 36, trong khi Điều 41 và các Điều lao động ở phần Quyết định dẫn năm 2019. Cùng mẫu này, Tòa dẫn **khoản 2 Điều 1 của Luật sửa đổi năm 2025**, còn gold gắn khoản đó với Điều 1 của bộ luật gốc. Kiểm tra lại số hiệu và phiên bản cho từng nhãn. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta1989838t1cvn/) · [Bộ luật Lao động 2019](https://vanban.chinhphu.vn/?docid=198540&pageid=27160) |
| `102416` | Gold ghi **khoản 1 Điều 194 Bộ luật Hình sự 2015**. Bản án dẫn Điều 194 của **Bộ luật Hình sự 1999** khi đối chiếu với Điều 249 của **Bộ luật Hình sự 2015**. Sửa phiên bản và ghi rõ vai trò của mỗi viện dẫn trong phần lập luận. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta102416t1cvn/) |
| `1851171` | Phần Quyết định của bản án tranh chấp hụi thực sự dẫn **Điều 271 Bộ luật Dân sự 2015**. Điều 271 quy định về quyền bề mặt, còn **Điều 471** quy định về họ, hụi, biêu, phường. Lưu nguyên văn viện dẫn và chuyển người rà soát phân xử Điều nào sẽ được tính điểm theo mục tiêu benchmark. [PDF bản án](https://congbobanan.toaan.gov.vn/3ta1851171t1cvn/) · [Bộ luật Dân sự 2015](https://vanban.chinhphu.vn/?docid=183188&pageid=27160) |

Kho luật có trường hợp thiếu toàn văn. Bản ghi `177815` của **Luật Đất đai 2024** có số hiệu `31/2024/QH15` và trường `full_content` rỗng. Công cụ hiện tại sẽ không trả được nội dung các Điều được gắn nhãn. Ngoài ra, một số Điều nằm trong bản ghi của văn bản sửa đổi. Chẳng hạn, Điều 7a và 7b của Luật Thi hành án dân sự có trong Luật sửa đổi `64/2014/QH13`. Các nhãn này cần trỏ đến đúng bản ghi chứa nội dung. [Luật Đất đai 2024](https://vanban.chinhphu.vn/?docid=211189&pageid=27160) · [Luật sửa đổi Luật Thi hành án dân sự 2014](https://vanban.chinhphu.vn/default.aspx?docid=178133&pageid=27160)

## Đề nghị cho vòng rà soát tiếp theo

1. **Chốt mục tiêu gắn nhãn.** Nếu bài đo khả năng truy hồi căn cứ Tòa đã viện dẫn, lưu đoạn làm bằng chứng và phân biệt căn cứ Tòa áp dụng, căn cứ Tòa dùng để đối chiếu và viện dẫn của các bên. Nếu bài đo khả năng tìm Rule từ Facts và Issues, có thể bổ sung quy tắc áp dụng mà Tòa không nêu rõ. Với mỗi nhãn bổ sung, ghi Issue liên quan, lý do đưa vào gold và phiên bản văn bản áp dụng.
2. **Chuẩn hóa đơn vị chấm.** Đề nghị dùng cấp Điều làm đơn vị chính, giữ Khoản và Điểm trong dữ liệu để truy vết. Hiện có **275 lượt nhãn ở cấp văn bản**. Sau khi gộp theo logic của bộ chấm, **10.347 lượt nhãn còn 9.424 mục**. Cần xử lý nhất quán các nhãn chỉ có tên văn bản và các trường hợp cùng Điều xuất hiện ở nhiều Khoản hoặc Điểm.
3. **Bổ sung bằng chứng cho từng nhãn.** Lưu `case_id`, vị trí và đoạn viện dẫn trong bản án nếu có, ID bản ghi trong kho luật, số hiệu, Điều/Khoản/Điểm và phiên bản áp dụng. Với nhãn thiếu toàn văn trong kho, bổ sung nội dung hoặc đánh dấu riêng để báo cáo độ phủ trước khi tính điểm retrieval.
4. **Rà lại những mẫu có sẵn đáp án trong Facts.** Có **74 mẫu** mà Facts đã nêu ít nhất một cặp Điều và văn bản trùng gold theo kiểm tra tự động. Nếu mục tiêu là tìm quy tắc từ tình tiết, đề nghị che viện dẫn sẵn hoặc báo cáo điểm riêng cho nhóm này.

Các tệp đối chiếu đi kèm gồm [danh sách ưu tiên rà soát](output/legal_statutes_audit/review_queue.csv), [đối chiếu từng nhãn](output/legal_statutes_audit/labels.csv), [đối chiếu từng mẫu](output/legal_statutes_audit/cases.csv) và [số liệu tổng hợp](output/legal_statutes_audit/summary.json). Danh sách ưu tiên đặt các trường hợp đã xác minh lên đầu và giữ cả những trường hợp cần kiểm tra thủ công.
