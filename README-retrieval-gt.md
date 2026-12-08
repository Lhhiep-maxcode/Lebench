# Ground truth cho benchmark retrieval điều luật (`retrieval_gt`)

Package `retrieval_gt` xây bộ dữ liệu đánh giá **riêng cho tool search** (retrieval điều luật), tách khỏi
agent/LLM của harness. Kết quả gồm corpus cấp Điều, truy vấn và qrels có điểm mức độ liên quan, theo định
dạng BEIR. Dùng kết quả này để so sánh các method retrieval (BM25, dense, hybrid, reranker, ...) trước khi
chọn method cho harness.

## 1. Ý tưởng

Truy vấn **không** lấy từ Issue của bộ rule-recall, cũng không lấy từ LLM đang được đánh giá. Truy vấn lấy từ
**lập luận của thẩm phán**:

1. Trong phần *Nhận định / Xét thấy* của bản án, Tòa án trích một điều luật nội dung để giải quyết một vấn
   đề, ví dụ: *"…các bên có thỏa thuận trả lãi nhưng không xác định rõ lãi suất nên theo khoản 2 Điều 468
   Bộ luật dân sự…"*.
2. Mọi trích dẫn trong đoạn đó bị che (`[QUY ĐỊNH CẦN TÌM]` cho điều mục tiêu, `[QUY ĐỊNH]` cho các trích dẫn
   khác). LLM viết lại thành truy vấn độc lập: một **câu hỏi** ngắn và một **tình huống** khái quát. Truy vấn
   không được chứa tên luật, số điều, tên người.
3. Gold là điều luật mà thẩm phán đã trích, ánh xạ tới đúng **phiên bản** luật theo năm ghi trong bản án
   hoặc theo ngày tuyên án.
4. Một LLM mạnh chấm lại gold và các điều lân cận (S3). Sau khi chạy các method retrieval, LLM chấm thêm các
   kết quả top-k chưa được chấm (pooling, S4). Người duyệt một mẫu để đo độ đồng thuận LLM–người (S5).

Cách làm theo họ *citation-context* (CLERC, LePaRD), kết hợp *LLM relevance judging* (UMBRELA / TREC RAG).

```
vietnamese-legal-corpus ──S0 build-corpus──► units.sqlite (1 Điều = 1 đơn vị) + law_index.json (phiên bản luật)
cbba-toaan-gov-vn ───────S1 mine──────────► candidates.jsonl (đoạn nhận định đã che + gold)
                         S2 rewrite (LLM) ─► rewrites.jsonl (question / situation + kiểm tra rò rỉ)
                         S3 verify  (LLM) ─► verified.jsonl (điểm 0–3 cho gold + 2 điều lân cận)
                         S6 export ────────► export/ (BEIR: corpus, queries, qrels test/dev)
   các method retrieval ─ bm25-run / run ngoài ─► runs/*.trec
                         S4 judge-pool (LLM) ► judgments.jsonl ─► S6 export lại (qrels đầy đủ hơn)
                         S5 audit-export / audit-score (người duyệt, κ LLM–người)
                         evaluate (Recall@k, nDCG@10, MRR@10, judged@10)
```

## 2. Cài đặt

```bash
python3 -m pip install -r requirements-retrieval-gt.txt
# chỉ khi dùng RGT_LLM_PROVIDER=litellm:
python3 -m pip install litellm
```

Cần Python ≥ 3.10. Hai corpus phải có sẵn trên máy (thư mục `corpus/` bị gitignore). Đường dẫn khai báo
trong `.env`.

## 3. Cấu hình (`.env`)

Sao chép `.env.example` thành `.env` rồi sửa. Mọi giá trị phụ thuộc máy (đường dẫn, endpoint, model, key)
đều nằm trong `.env`, nên chuyển server chỉ cần sửa file này.

- Giá trị trong `.env` **ghi đè** biến đã export sẵn trong shell, để tránh một `OPENAI_API_KEY` cũ trong
  profile che mất key của dự án. Khi ghi đè, chương trình in cảnh báo (không in giá trị). Đặt
  `RGT_ENV_NO_OVERRIDE=1` nếu muốn shell thắng.
- Đường dẫn tương đối tính từ thư mục gốc repo, không phụ thuộc thư mục đang đứng.
- Dùng file `.env` khác: `python -m retrieval_gt --env-file /path/khac.env ...`.
- Đổi thư mục làm việc cho một lệnh: `--work-dir output/thu_nghiem`.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `RGT_LEGAL_CORPUS_DIR` | `corpus/vietnamese-legal-corpus` | Snapshot kho luật (`data/train-*.jsonl.gz`) |
| `RGT_JUDGMENT_CORPUS_DIR` | `corpus/cbba-toaan-gov-vn` | Kho bản án (`documents-*.parquet`) |
| `RGT_WORK_DIR` | `output/retrieval_gt` | Nơi ghi mọi kết quả |
| `RGT_BENCHMARK_FILES` | `input/*.jsonl` | Bản án dùng trong các benchmark này không bao giờ được khai thác (glob, cách nhau bởi dấu phẩy). Chỉ đọc id bản án và số hiệu vụ việc, không đọc nội dung |
| `RGT_WORKERS` | `min(16, số CPU)` | Số tiến trình cho build-corpus / mine / bm25-run |

**LLM.** Mỗi trường được tra theo thứ tự `RGT_LLM_<ROLE>_<FIELD>`, rồi `RGT_LLM_<FIELD>`, rồi biến dự phòng
`OPENAI_*`. Có 3 role: `REWRITE` (S2), `VERIFY` (S3), `JUDGE` (S4). Mỗi role có thể dùng model, endpoint và
key riêng.

| Trường | Mặc định | Ý nghĩa |
|---|---|---|
| `PROVIDER` | `openai` | `openai`: SDK openai, dùng cho mọi endpoint OpenAI-compatible (OpenAI, vLLM, SGLang, TGI, llama.cpp, LiteLLM proxy). `litellm`: LiteLLM SDK. `mock`: trả lời giả lập offline, không tốn tiền |
| `MODEL` | dự phòng `OPENAI_MODEL` | Model id. Với litellm dùng dạng `hosted_vllm/<tên>`, `openai/<tên>`, ... |
| `BASE_URL` | dự phòng `OPENAI_BASE_URL` | Ví dụ `http://10.0.0.5:8000/v1` |
| `API_KEY` | dự phòng `OPENAI_API_KEY` | Server nội bộ không cần key thì để `EMPTY` |
| `MAX_TOKENS` | `4096` | Giới hạn token sinh ra, kể cả token reasoning |
| `MAX_TOKENS_PARAM` | `max_tokens` | `max_tokens`, `max_completion_tokens` hoặc `none`. Server từ chối thì tự đổi |
| `TEMPERATURE` | rỗng (không gửi) | Model reasoning thường từ chối tham số này |
| `REASONING_EFFORT` | rỗng | Ví dụ `low` |
| `RESPONSE_FORMAT` | `json_object` | `none` nếu server không hỗ trợ. Server từ chối thì tự bỏ |
| `EXTRA_BODY` | rỗng | JSON gộp vào request, ví dụ `{"chat_template_kwargs": {"enable_thinking": false}}` |
| `CONCURRENCY` | `8` | Số request song song |
| `TIMEOUT`, `MAX_RETRIES` | `300`, `6` | Retry/backoff do SDK xử lý (lỗi 429/5xx/mạng) |
| `PRICE_INPUT_PER_M`, `PRICE_OUTPUT_PER_M` | rỗng | USD/1M token, chỉ để ước tính chi phí và dùng cho `--max-cost` |

Ví dụ cấu hình:

```bash
# OpenAI cloud: model rẻ viết truy vấn, model mạnh quyết định gold
RGT_LLM_MODEL=gpt-6-luna
RGT_LLM_VERIFY_MODEL=gpt-6.1-terra
RGT_LLM_JUDGE_MODEL=gpt-6.1-terra

# Model tự host bằng vLLM (OpenAI-compatible)
RGT_LLM_PROVIDER=openai
RGT_LLM_BASE_URL=http://10.0.0.5:8000/v1
RGT_LLM_API_KEY=EMPTY
RGT_LLM_MODEL=Qwen/Qwen3-235B-A22B-Instruct
RGT_LLM_EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}

# Qua LiteLLM SDK
RGT_LLM_PROVIDER=litellm
RGT_LLM_MODEL=hosted_vllm/Qwen/Qwen3-235B-A22B-Instruct
RGT_LLM_BASE_URL=http://10.0.0.5:8000/v1
```

Kiểm tra cấu hình: `python -m retrieval_gt show-config` in đường dẫn và tham số LLM, không in key.
`python -m retrieval_gt check-llm` gửi một request nhỏ cho từng role.

## 3b. Bàn giao sang server khác

**1. Code.** Lấy repo, nhánh chứa `retrieval_gt/`. Các file benchmark `input/*.jsonl` đã nằm trong git, nên
đi theo code; bước loại trừ bản án cần chúng.

**2. Dữ liệu** (bị gitignore, phải chép riêng). Chỉ cần các phần sau:

| Nguồn | Cần chép | Dung lượng | Không cần |
|---|---|---|---|
| Kho luật | `vietnamese-legal-corpus/data/train-*.jsonl.gz` | ~0,5 GB | `index.faiss`, `id_map.jsonl` |
| Kho bản án | `cbba-toaan-gov-vn/documents-*.parquet` (16 file) | ~4,4 GB | `embeddings-*.parquet` (~33 GB) |

Không cần chép `output/`: S0 build lại trong khoảng 30 giây.

**3. Môi trường.** Python ≥ 3.10, rồi `python3 -m pip install -r requirements-retrieval-gt.txt`.
Tài nguyên: 16 CPU (đặt `RGT_WORKERS` cho phù hợp), khoảng 14 GB RAM cho `bm25-run`, khoảng 8 GB đĩa
cho `RGT_WORK_DIR`.

**4. `.env`.** `cp .env.example .env`, rồi sửa:

- `RGT_LEGAL_CORPUS_DIR`, `RGT_JUDGMENT_CORPUS_DIR`: đường dẫn tới dữ liệu đã chép (tuyệt đối, hoặc
  tương đối so với repo).
- `RGT_LLM_BASE_URL`, `RGT_LLM_API_KEY` (`EMPTY` nếu server không cần key), `RGT_LLM_MODEL` (đúng id
  mà `GET /v1/models` trả về).
- `RGT_LLM_CONCURRENCY`: theo sức server, thường 32–64 với vLLM.
- Model có chế độ suy nghĩ: tăng `RGT_LLM_MAX_TOKENS` (ví dụ 8192), hoặc tắt suy nghĩ bằng `RGT_LLM_EXTRA_BODY`.
  Phần `<think>…</think>` tự được bỏ trước khi parse JSON.
- Để trống `RGT_LLM_PRICE_*`; khi đó `--max-cost` bị bỏ qua (có cảnh báo).
- Không để sót dòng `RGT_LLM_VERIFY_*` / `RGT_LLM_JUDGE_*` trỏ tới model không có trên server. Các dòng
  theo role thắng dòng chung.

**5. Kiểm tra rồi chạy.**

```bash
python3 -m unittest discover -s tests -p 'test_retrieval_gt_*.py'   # logic, không gọi LLM thật
python3 -m retrieval_gt show-config                                   # đường dẫn + tham số LLM (không in key)
python3 -m retrieval_gt check-llm                                     # 1 request nhỏ cho mỗi role
PYTHON=python3 scripts/retrieval_gt_smoke.sh output/retrieval_gt_smoke   # vài chục request, toàn pipeline
```

Smoke test chạy qua thì làm theo mục 5, trong `tmux` hoặc `nohup` vì các bước LLM chạy lâu. Bị ngắt thì chạy
lại đúng lệnh đó: các mục đã xong được bỏ qua.

## 4. Chạy thử nhanh (smoke test)

```bash
PYTHON=python3 scripts/retrieval_gt_smoke.sh output/retrieval_gt_smoke
```

Script chạy toàn bộ các bước trên dữ liệu thật với giới hạn nhỏ: 40 ứng viên, khoảng 8 lời gọi rewrite,
8 verify, 4 judge. Mỗi bước LLM dừng khi chi phí ước tính vượt `--max-cost 0.5` USD, nếu đã khai giá. Hai lưu ý:

- `bm25-run` index toàn corpus, mất khoảng 2–3 phút và khoảng 14 GB RAM.
- Đã có `units.sqlite` thì đặt `RGT_SHARED_CORPUS_DIR=<work>/corpus` để dùng lại, khỏi build lại.

Chạy thử không tốn tiền (LLM giả lập):

```bash
RGT_ENV_NO_OVERRIDE=1 RGT_LLM_PROVIDER=mock scripts/retrieval_gt_smoke.sh output/retrieval_gt_dryrun
```

## 5. Chạy đầy đủ

```bash
python -m retrieval_gt build-corpus --progress          # S0, ~30 s, 1.07M Điều, units.sqlite ~2.6 GB
python -m retrieval_gt mine --target 10000 --sample-rate 0.1 --progress  # S1, ~2 phút, ~7,8k ứng viên
python -m retrieval_gt rewrite --progress               # S2, 1 lời gọi / ứng viên (+ retry khi rò rỉ)
python -m retrieval_gt verify --progress                # S3, 1 lời gọi / ứng viên đạt S2
python -m retrieval_gt export --progress                # S6, qrels v1 + corpus.jsonl (~2,6 GB, ~1 phút)
python -m retrieval_gt bm25-run                         # run BM25 -> runs/bm25.trec
#   đặt thêm run của các method khác (định dạng TREC, id truy vấn và id Điều như export) vào <work>/runs/
python -m retrieval_gt judge-pool --depth 10 --progress # S4, chấm phần top-10 chưa có điểm
python -m retrieval_gt export --skip-corpus             # qrels cuối cùng
python -m retrieval_gt audit-export --n 300             # S5, gửi audit/audit_sheet.csv cho người duyệt
python -m retrieval_gt audit-score --file audit/audit_sheet_filled.csv
python -m retrieval_gt evaluate --run <work>/runs/bm25.trec --split test
```

**Resume.** Mọi bước LLM ghi từng bản ghi ngay khi xong. Chạy lại cùng lệnh sẽ bỏ qua bản ghi đã xong và gửi
lại các bản ghi `api_error`. Đọc kết quả luôn lấy bản ghi mới nhất theo khóa.

**Đổi prompt hoặc model.** Khi sửa prompt trong `retrieval_gt/prompts.py`, phải tăng hằng
`REWRITE_VERSION` / `VERIFY_VERSION` / `JUDGE_VERSION`. Bước LLM từ chối chạy nếu file kết quả cũ được tạo
bằng version prompt khác (ghi trong `run_meta.json`), để không trộn hai version trong một bộ GT. Khi đó dời
file cũ đi hoặc dùng `--work-dir` khác. Mỗi bản ghi cũng lưu `model` và `prompt_version`. Đổi model không
bị chặn: bản ghi đã xong được giữ, chỉ mục chưa xong chạy bằng model mới.

**Kiểm soát chi phí:**

- `--limit N` gửi tối đa N mục trong lần chạy.
- `--max-cost USD` ngừng gửi khi chi phí ước tính của lần chạy đạt ngưỡng; cần khai `RGT_LLM_*_PRICE_*`.
- Lỗi xác thực, không có model hoặc bị cấm (401/403/404) dừng cả bước ngay với mã thoát 2, thay vì đánh lỗi
  từng mục.
- `stats.json` và `run_meta.json` của mỗi bước ghi số lời gọi, token, chi phí ước tính và cấu hình LLM
  (không có key).

**Số ứng viên thật** (đo trên toàn bộ 1,54M bản án, 16 tiến trình):

| `--sample-rate` | Bản án lấy mẫu | Ứng viên hợp lệ | Chọn được (`--target 10000`) | Thời gian |
|---|---|---|---|---|
| 0.05 (mặc định) | 103.102 | 62.760 | 6.757 | 1m13s |
| 0.1 | 177.975 | 104.926 | 7.794 (2.727 Điều, 81 luật) | 1m46s |

Không đạt 10k vì trần `--per-unit-cap 5`: bản án tập trung vào ít Điều, 947 Điều đã chạm trần. Muốn nhiều hơn
thì tăng trần, nhưng tập sẽ lệch về các Điều phổ biến (BLDS, BLHS, Luật Đất đai). Nên giữ trần và chấp nhận
khoảng 7–8k ứng viên, tức tối đa khoảng 15k truy vấn (question + situation).

**Ước tính khối lượng** cho khoảng 7,8k ứng viên, đo số ký tự prompt khi chạy thử:

| Bước | Số lời gọi | Token vào / lời gọi | Token ra / lời gọi |
|---|---|---|---|
| S2 rewrite | ~7,8k (+ ≤ 1 retry nếu rò rỉ) | ~1–2k | ~200–300 |
| S3 verify | ~6–7k | ~2–3k | ~150 |
| S4 judge (10 Điều / lời gọi) | ~16k với 4k truy vấn × 40 Điều trong pool | ~6–7k | ~100 |

Tổng khoảng 130M token vào và 5M token ra; phần lớn thuộc S4, có thể giảm bằng `--max-queries` hoặc
`--depth`. Model reasoning sinh thêm token ẩn, có thể gấp 3–5 lần token ra.

## 6. Chi tiết từng bước

### S0 `build-corpus`
- **Tách Điều.** Mỗi dòng bắt đầu bằng `Điều N.` / `Điều N:` / `Điều N` (N có thể là `7a`) là đầu một Điều.
  Tiêu đề lấy ở cùng dòng, hoặc dòng kế tiếp nếu dòng đầu trống (ví dụ Luật Thương mại 2005). Text của Điều
  kéo tới Điều sau hoặc tới tiêu đề Phần/Chương/Mục sau. Đường dẫn cấu trúc lưu dạng
  `Phần thứ ba… > Chương XVI… > Mục 4…`.
- **Id đơn vị** là `<doc_id>-D<số điều>`, ví dụ `95942-D468`. Số Điều trùng trong một văn bản (thường do
  luật sửa đổi trích lại điều cũ) có hậu tố `~2`, `~3`. Văn bản không có Điều thành một đơn vị `-D0`, cắt ở
  20k ký tự.
- **Loại trừ** bản dịch (`Bản dịch văn bản`) và văn bản rỗng. Kết quả: 147.836 văn bản, 1.072.682 đơn vị.
- **`law_index.json`.** Khóa là tên luật đã chuẩn hóa (`dan su`, `hon nhan va gia dinh`, ...). Mỗi khóa
  chứa các phiên bản Bộ luật / Luật / Pháp lệnh gốc (không gồm luật sửa đổi), kèm ngày hiệu lực và ngày hết
  hiệu lực.

### S1 `mine`
Mỗi bản án được lấy mẫu theo hash ổn định của `doc_name`. Tỉ lệ mặc định là `--sample-rate 0.05`; riêng
Labor = 1.0, Commercial và Administrative = 0.5, vì các loại này ít bản án. Với mỗi trích dẫn
`citations_law` loại provision:

1. **Loại trừ bản án benchmark.** Bỏ bản án có trong `RGT_BENCHMARK_FILES`, và các bản án cùng số hiệu vụ
   việc (chuỗi sơ thẩm–phúc thẩm), để truy vấn retrieval không sinh từ chính các case dùng chấm agent. Cách so
   số hiệu này dư thừa: số như `1/2018/DS-ST` lặp lại giữa các tòa,
   nên loại thêm khoảng 7% bản án được lấy mẫu. Tắt bằng `--no-chain-exclusion`.
2. **Chỉ lấy trích dẫn trong phần Nhận định/Xét thấy**, tức là trước tiêu đề QUYẾT ĐỊNH.
3. **Chỉ lấy Bộ luật / Luật / Pháp lệnh có tên.** Trích dẫn Nghị định / Nghị quyết / Thông tư trong dữ liệu
   gần như không có tên văn bản nên bị bỏ.
4. **Chọn phiên bản luật:**
   - Ưu tiên năm ghi rõ trong trích dẫn hoặc ngay sau tên luật (ví dụ "Luật đất đai năm 2003").
   - Không có năm thì lấy bản đang có hiệu lực ở ngày tuyên án.
   - Nếu bản mới có hiệu lực chưa quá `--ambiguity-days 730` ngày tính tới ngày tuyên án, bản cũ vẫn có thể
     được áp dụng, nên trích dẫn bị bỏ (`version_ambiguous`), không đoán.
5. **Bỏ luật thủ tục** (tố tụng, thi hành án, án phí–lệ phí, tổ chức tòa án, ...) và bỏ các Điều có tiêu đề
   về án phí, kháng cáo, thẩm quyền, thụ lý, ... (`--keep-procedural` để giữ).
6. **Lấy đoạn văn chứa trích dẫn**, nối thêm đoạn trước nếu đoạn quá ngắn, cắt quanh trích dẫn nếu dài hơn
   `--context-chars` ký tự. Bỏ đoạn bắt đầu bằng "Căn cứ / Áp dụng / Vì các lẽ trên" (chỉ liệt kê căn cứ),
   và đoạn trích quá `--max-provisions` điều.
7. **Che trích dẫn** trên bản đã bỏ dấu, nên nhận được cả lỗi OCR như "c ủa Luật…". Phần tóm tắt nội dung vụ
   án (`--facts-chars`) cũng được che.
8. **Lấy mẫu phân tầng** theo category, phân bổ theo căn bậc hai số ứng viên, với tối đa
   `--per-unit-cap 5` truy vấn trên mỗi Điều và `--per-judgment-cap 2` trên mỗi bản án.

`mine/stats.json` đếm lý do loại của từng trích dẫn, để biết mỗi bộ lọc bỏ bao nhiêu.

### S2 `rewrite`
LLM nhận đoạn nhận định đã che và tóm tắt vụ án đã che, rồi trả về `{usable, legal_issue, question,
situation}`. Kiểm tra rò rỉ bằng luật cứng:

- số điều/khoản/điểm;
- số hiệu văn bản;
- tên luật (từ `law_index`), "Bộ luật", "Pháp lệnh";
- tên viết tắt (BLDS, BLHS, ...);
- token che còn sót;
- đoạn trùng liên tiếp dài từ `--max-common-run 8` token trở lên với text của Điều gold.

Vi phạm thì yêu cầu viết lại một lần (`--leak-retries 1`). Mỗi kiểu truy vấn được xét riêng. Trạng thái:

- `ok`: ít nhất một kiểu sạch;
- `leak`: cả hai kiểu đều rò rỉ;
- `unusable`: LLM đánh giá đoạn văn không dùng được.

Mỗi truy vấn kèm các đặc trưng trùng từ vựng với gold (`heading_token_recall`, `query_token_in_article`,
`longest_common_run`), để sau này tách nhóm truy vấn khó về mặt từ vựng.

### S3 `verify`
LLM chấm điểm 0–3 cho Điều gold và `--neighbours 2` Điều gần nhất cùng văn bản. Thứ tự các Điều được xáo
trộn có seed, nên gold không luôn ở vị trí [A]. LLM chấm riêng cho question và situation, và cho biết truy vấn
có `self_contained` hay không.

| Điểm | Nghĩa |
|---|---|
| 3 | Trực tiếp quy định và giải quyết vấn đề (căn cứ chính) |
| 2 | Cung cấp một phần căn cứ cần thiết |
| 1 | Cùng chủ đề nhưng không giúp trả lời |
| 0 | Không liên quan |

Một kiểu truy vấn được nhận khi gold đạt `--min-grade 2` trở lên và truy vấn `self_contained`. Điều lân cận
đạt từ 2 trở lên trở thành positive phụ.

### S6 `export`
Chia test/dev theo **bản án** (cùng bản án thì cùng split), mặc định 25% dev. Dev chỉ để chỉnh tham số như
trọng số RRF hay k, không dùng để train. Điểm nhỏ hơn `--min-grade` được ghi 0 trong qrels: vẫn tính là đã
chấm (cho `judged@10`), nhưng không được tính là relevant.

### S4 `judge-pool`
Lấy hợp các top-`--depth` của mọi run trong `<work>/runs/*.trec` (hoặc `--runs`), bỏ các cặp đã chấm, rồi
chấm theo lô `--batch-size 10` Điều mỗi lời gọi, thứ tự xáo trộn. Chạy lại thì chỉ chấm các cặp mới, ví dụ
khi thêm run của method mới. Sau đó chạy `export --skip-corpus` để gộp vào qrels.

### S5 `audit-export` / `audit-score`
`audit-export` lấy mẫu `--n` truy vấn phân tầng theo category. Mỗi truy vấn có một dòng gold và
`--extra-per-query` dòng khác (pool hoặc lân cận), để đo cả cặp liên quan lẫn không liên quan. Người duyệt
điền `human_query_ok` (1/0, chỉ dòng gold), `human_grade` (0–3) và `human_notes`. File CSV có BOM nên mở
thẳng bằng Excel được.

`audit-score` tính: tỉ lệ đồng thuận chính xác, đồng thuận nhị phân (≥2), Cohen κ nhị phân, κ có trọng số
bậc hai, ma trận nhầm lẫn, tỉ lệ truy vấn đạt yêu cầu, và độ chính xác của gold theo người. Nếu κ nhị phân
< 0,6 thì cần sửa prompt (tăng `*_VERSION` trong `prompts.py`) rồi chạy lại bước tương ứng.

## 7. Định dạng đầu ra (`<work>/export`)

```text
corpus.jsonl            {"_id": "95942-D468", "title": "Bộ luật Dân sự số 91/2015/QH13",
                         "text": "Phần thứ ba… > Chương XVI… > Mục 4…\nĐiều 468. Lãi suất\n1. …",
                         "metadata": {"doc_id": "95942", "article": "468", "heading": "Lãi suất",
                                      "loai_van_ban": "Bộ luật", "effective": "2017-01-01", ...}}
queries.jsonl           {"_id": "1001:95942-D468#q", "text": "Lãi suất được xác định thế nào khi …?",
                         "metadata": {"style": "question", "split": "test", "category": "Civil",
                                      "gold_unit": "95942-D468", "law_key": "dan su", "judgment_id": "1001",
                                      "version_method": "judgment_date", "longest_common_run": 3, ...}}
queries_question.jsonl, queries_situation.jsonl   (mỗi file một kiểu)
qrels/test.tsv, qrels/dev.tsv                     query-id <TAB> corpus-id <TAB> score (0, 2, 3)
judgments_detail.jsonl  {"qid", "unit_id", "grade" (0–3 gốc), "source": gold|neighbour|pool, "stage", "model"}
stats.json
```

Id truy vấn là `<judgment>:<unit>#q` (question) hoặc `#s` (situation). Run của method khác phải dùng đúng id
truy vấn và id Điều này, định dạng TREC: `qid Q0 unit_id rank score tag`.

### File trung gian (đầu vào/đầu ra giữa các bước)

Mọi file `.jsonl` được ghi nối tiếp. Khi đọc, bản ghi mới nhất theo khóa thắng.

| File | Khóa | Nội dung chính |
|---|---|---|
| `corpus/units.sqlite` | `units.id` | Bảng `units(id, doc_id, ord, article, dup, heading, path, text)` và `docs(...)` |
| `corpus/law_index.json` | tên luật chuẩn hóa | Danh sách phiên bản `{doc_id, title, type, so_ky_hieu, issued, effective, expired, years}` |
| `mine/candidates.jsonl` | `cand_id` = `<judgment>:<unit>` | `unit_id`, `law_key`, `version_method`, `citation_ref`, `context`, `masked_context`, `facts_excerpt`, `category`, `judgment_date` |
| `rewrite/rewrites.jsonl` | `cand_id` | `status` ok/leak/unusable/api_error; `styles.{question,situation}` = `{text, leaks[], heading_token_recall, query_token_in_article, longest_common_run}` |
| `verify/verified.jsonl` | `cand_id` | `status` accepted/rejected/api_error; `label_order` (nhãn → Điều); `styles.<style>` = `{gold_grade, self_contained, grades{unit: 0–3}, accepted}` |
| `runs/*.trec` | | Run TREC của các method |
| `judge/judgments.jsonl` | `item_id` = `<qid>\|<hash lô>` | `qid`, `grades{unit: 0–3}`, `sources{unit: [run]}` |
| `audit/audit_sheet.csv` | `row_id` | Bảng cho người duyệt (S5) |

Bản ghi lỗi API có `status: api_error` và `error` (đã che key). Mỗi bản ghi LLM có `usage{calls,
prompt_tokens, completion_tokens}`.

## 8. Kiểm thử

```bash
python3 -m unittest discover -s tests -p 'test_retrieval_gt_*.py'
```

- `test_retrieval_gt_units.py` kiểm tra:
  - cấu hình `.env` và thứ tự ưu tiên;
  - che trích dẫn, phát hiện rò rỉ;
  - tách Điều, chọn phiên bản luật;
  - tách phần bản án, ngữ cảnh, loại trừ benchmark;
  - lấy mẫu có trần;
  - parse JSON, retry, che key;
  - runner (resume, `--limit`, `--max-cost`, lỗi fatal);
  - κ, metrics.
- `test_retrieval_gt_integration.py` kiểm tra:
  - SDK `openai` và `litellm` gọi HTTP thật tới một server OpenAI-compatible giả lập: dạng request, tự đổi
    `max_tokens` thành `max_completion_tokens` (cả khi nhiều luồng bị từ chối cùng lúc), key hết hạn thì dừng;
  - toàn bộ CLI pipeline trên corpus tổng hợp, chạy với `mock`, qua `openai` và qua `litellm`;
  - logic retry khi rò rỉ, ánh xạ nhãn bị xáo trộn của S3.
- Các test cần `openai`/`litellm` tự bỏ qua nếu chưa cài.

## 9. Giới hạn đã biết

- Gold chỉ là Điều của Bộ luật/Luật/Pháp lệnh gốc. Điều được sửa đổi bởi luật sửa đổi, Nghị định, Thông tư
  và Nghị quyết HĐTP chưa làm gold, vì trích dẫn trong dữ liệu bản án thiếu tên văn bản.
- **Văn bản hợp nhất trong corpus có thể chứa cùng nội dung với gold.** S3 không bắt được trường hợp này;
  chỉ S4 (pooling + chấm) bổ sung được. Vì vậy nên chạy S4 với nhiều method trước khi chốt số liệu.
- **Corpus có lỗ hổng**, ví dụ thiếu Luật Đất đai 2024. Bản án áp dụng các luật này bị bỏ
  (`no_version_in_force`).
- **Tách Điều dựa trên regex.** Dòng trích lại "Điều N." trong luật sửa đổi tạo đơn vị trùng (hậu tố `~k`),
  và các đơn vị này không bao giờ là gold.
- **Ngày tuyên án hỏng.** 54 bản án có ngày sai định dạng (ví dụ `2020-13-13`). Với các bản án này, chỉ
  trích dẫn có năm ghi rõ mới được giữ.
- **OCR của bản án có lỗi tách chữ** ("Nguy ễn"). Phần che đã chịu được các lỗi phổ biến, nhưng không tuyệt
  đối; truy vấn sinh ra vẫn qua bộ kiểm tra rò rỉ.
