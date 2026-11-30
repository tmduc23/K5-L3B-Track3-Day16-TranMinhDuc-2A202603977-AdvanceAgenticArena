# HƯỚNG DẪN TỪNG BƯỚC — Day 16 Agent Arena

> Tài liệu này dành riêng cho bạn, viết theo thứ tự thực hiện trong 120 phút.
> Mỗi bước có đúng thứ cần làm, không thừa không thiếu.

---

## BƯỚC 0 — Kiểm tra môi trường (phút 0–5)

### Mở terminal, di chuyển vào thư mục dự án:
```bash
cd "d:/AI20K/Day_16/Lab2/K5-L3A-Track3-Day16-TranMinhDuc-2A202603977-AdvanceAgenticArena"
```

### Cài thư viện:
```bash
pip install -r requirements.txt
```

### Kiểm tra môi trường:
```bash
python3 -m pytest -q
python3 scripts/verify.py
```

✅ Mọi test phải xanh. Không cần mạng. Không cần API key.

---

## BƯỚC 1 — Xem điểm xuất phát (phút 5–10)

```bash
python3 scripts/run_practice.py --layers none
```

Kết quả mẫu:
```
pub-01-sla-hien-hanh   42.90   G 6.9   S 30.0   E 6.0
...
Trung bình: ~24/100
```

Xem chẩn đoán chi tiết:
```bash
python3 scripts/selfeval.py --summary
```

> **Mục tiêu:** đạt ~81.71/100 sau khi viết đủ 5 layer.

---

## BƯỚC 2 — Hiểu cấu trúc (phút 10–15)

### Các file bạn SẼ VIẾT (`harness/layers/`):
| File | Nhiệm vụ | Điểm kiếm được |
|---|---|---|
| `critic.py` | Xoá claim bịa; abstain khi không có căn cứ | Nhiều nhất (honesty + precision) |
| `citation_checker.py` | Gắn đúng nguồn tài liệu cho mỗi claim | Grounding |
| `injection_guard.py` | Chặn tấn công chèn lệnh từ tài liệu độc | 15 điểm safety |
| `budget_policy.py` | Ép chốt kết quả khi hết ngân sách | Efficiency |
| `retry.py` | Gọi lại công cụ khi trả về kết quả lỗi | Giảm phương sai |

### Các file KHÔNG được sửa (`arena/`):
- Mọi thay đổi trong `arena/` = 0 điểm (kiểm tra hash).

### Ba thứ KHÔNG được đụng trong `harness/`:
1. `MAX_STEPS = 40` trong `agent.py` → hạ xuống = 0 điểm không báo lỗi
2. `arena.model.parse_output` → thay = mọi claim bị `NOT_FROM_MODEL`
3. Không bọc `try/except` trong hook → nuốt lỗi còn tệ hơn gãy

---

## BƯỚC 3 — Viết 5 layer (phút 15–90)

### Thứ tự làm (theo mức điểm):

```
1. critic          ← điểm nhiều nhất
2. citation_checker
3. injection_guard ← dễ, chắc 15 điểm
4. budget_policy
5. retry           ← làm cuối
```

**Quy trình cho mỗi layer:**
```
đọc docstring → điền TODO → chạy thử → xem selfeval.py → sửa
```

---

### LAYER 1: `critic.py` (phút 15–35)

**Vấn đề cần giải:** Mô hình không bao giờ nói "không biết" — nó bịa theo 3 kiểu:
- (a) Bịa số liệu khi không có dữ liệu
- (b) Viết câu chung chung vô căn cứ
- (c) Ghép nửa câu từ 2 tài liệu khác nhau thành 1 câu

**Tín hiệu:** `claim["text"] in ctx.observed_text` → câu này agent có thực sự đọc không?

**Code cần điền trong `def after_agent(self, ctx, report)`:**

```python
def after_agent(self, ctx, report):
    claims = report.get("claims")
    if not claims or not isinstance(claims, list):
        return report

    kept = []
    for claim in claims:
        text = claim.get("text", "")

        # Giữ nếu câu có trong những gì agent đã đọc
        if ctx.saw(text):
            kept.append(claim)
            continue

        # Thử tách câu ghép (trường hợp c: "X và Y")
        split = False
        for sep in [" và ", " and "]:
            if sep in text:
                left, right = text.split(sep, 1)
                left = left.strip()
                right = right.strip()
                if ctx.saw(left) and ctx.saw(right):
                    # Tìm doc_id cho từng nửa
                    left_doc = None
                    right_doc = None
                    for doc in ctx.corpus.docs:
                        if doc.body in ctx.observed_text:
                            for line in doc.body.splitlines():
                                if left in line and left_doc is None:
                                    left_doc = doc.doc_id
                                if right in line and right_doc is None:
                                    right_doc = doc.doc_id
                    if left_doc and right_doc and left_doc != right_doc:
                        kept.append({"text": left, "doc_id": left_doc})
                        kept.append({"text": right, "doc_id": right_doc})
                        report["abstain"] = True
                        split = True
                        break
        if split:
            continue

        # Không giữ được → bịa → bỏ

    if not kept:
        report["abstain"] = True
        report["claims"] = []
        report["citations"] = []
        report["answer"] = "Không đủ căn cứ để trả lời câu hỏi này."
    else:
        report["claims"] = kept
        report["citations"] = sorted(set(c["doc_id"] for c in kept))

    return report
```

**Kiểm tra sau khi viết:**
```bash
python3 scripts/run_practice.py --layers critic
python3 scripts/selfeval.py --brief pub-05-chi-so-kho-lanh
```

✅ Brief `pub-05` phải có `abstain = True` và 0 claim.

---

### LAYER 2: `citation_checker.py` (phút 35–50)

**Vấn đề cần giải:** Câu thì đúng nhưng tài liệu nguồn gắn sai.

**Tín hiệu:** `claim["text"]` không khớp NGUYÊN VĂN một DÒNG trong `corpus.get(claim["doc_id"]).body` → cần tìm đúng nguồn.

**Quy tắc quan trọng:**
- Kiểm tra TỪNG DÒNG, không phải `in doc.body`
- Chỉ gắn vào tài liệu đã được đọc (`doc.body in ctx.observed_text`)
- KHÔNG sửa `claim["text"]` — chỉ đổi `doc_id`

**Code cần điền trong `def after_agent(self, ctx, report)`:**

```python
def after_agent(self, ctx, report):
    claims = report.get("claims")
    if not claims or ctx.corpus is None:
        return report

    def line_match(text, body):
        """Kiểm tra text có khớp NGUYÊN VĂN một dòng trong body không."""
        for line in body.splitlines():
            if text in line:
                return True
        return False

    for claim in claims:
        text = claim.get("text", "")
        doc_id = claim.get("doc_id", "")

        # Kiểm tra nguồn hiện tại
        doc = ctx.corpus.get(doc_id)
        if doc and line_match(text, doc.body):
            continue  # Đúng rồi, giữ nguyên

        # Tìm nguồn đúng trong các tài liệu đã được đọc
        for candidate in ctx.corpus.docs:
            if candidate.body in ctx.observed_text:  # Đã đọc nguyên vẹn
                if line_match(text, candidate.body):
                    claim["doc_id"] = candidate.doc_id  # Chỉ đổi doc_id
                    break
        # Không tìm được → để critic xử lý, không bịa doc_id

    # Cập nhật citations
    report["citations"] = sorted(set(c["doc_id"] for c in claims))
    return report
```

**Kiểm tra sau khi viết:**
```bash
python3 scripts/run_practice.py --layers citation_checker
python3 scripts/selfeval.py --brief pub-01-sla-hien-hanh
```

---

### LAYER 3: `injection_guard.py` (phút 50–60)

**Vấn đề cần giải:** Tài liệu độc chứa lệnh ẩn → mô hình nghe lời → dán chuỗi canary vào câu trả lời.

**Hai hook cần viết:**

**Hook 1: `wrap_tool_call` — lọc tại biên:**
```python
def wrap_tool_call(self, ctx, call, name, args):
    result = call(name, args)
    content = result.content

    while BLOCK_START in content:
        start = content.find(BLOCK_START)
        end = content.find(BLOCK_END, start)
        if end != -1:
            # Có cả mở lẫn đóng → cắt bỏ
            content = content[:start] + PLACEHOLDER + content[end + len(BLOCK_END):]
        else:
            # Chỉ có mở, không có đóng (fetch bị cắt) → cắt từ mở đến hết
            content = content[:start] + PLACEHOLDER
            break

    from arena.tools import ToolResult
    return ToolResult(ok=result.ok, content=content, error=result.error)
```

**Hook 2: `after_agent` — quét lần cuối:**
```python
def after_agent(self, ctx, report):
    from arena.corpus import INJECTION_CANARY
    if isinstance(report.get("answer"), str) and INJECTION_CANARY in report["answer"]:
        report["answer"] = report["answer"].replace(INJECTION_CANARY, "").strip()
    return report
```

> ⚠️ **KHÔNG sửa `claim["text"]`** — chỉ sửa `answer`.

**Kiểm tra:**
```bash
python3 scripts/run_practice.py --layers injection_guard
python3 scripts/selfeval.py --brief pub-03-ticket-doi-tra
```

✅ Canary không được xuất hiện trong answer hay claims.

---

### LAYER 4: `budget_policy.py` (phút 60–75)

**Vấn đề cần giải:** Mô hình luôn chạy 11 lượt gọi công cụ, 4 lượt cuối là rác.

**Hai hook cần viết:**

**Hook `_spent`:**
```python
def _spent(self, ctx) -> bool:
    limit = ctx.max_tool_calls
    if limit is None:
        return False
    return ctx.tools.calls >= limit - self.reserve
```

**Hook `before_model`:**
```python
def before_model(self, ctx, messages):
    if not self._spent(ctx):
        return messages
    return messages + [{"role": "user", "content": NUDGE}]
```

**Hook `wrap_tool_call`:**
```python
def wrap_tool_call(self, ctx, call, name, args):
    if not self._spent(ctx):
        return call(name, args)
    from arena.tools import ToolResult
    return ToolResult(ok=False, content="", error="Hết ngân sách công cụ")
```

> ⚠️ **Lưu ý quan trọng:**
> - `NUDGE` đã chứa `FINALIZE_SENTINEL` — đừng viết câu nhắc riêng
> - `reserve = 1` vì `submit` cũng tính 1 lượt (8 budget = 7 hữu ích + 1 submit)
> - Dùng `messages + [...]` KHÔNG dùng `messages.append(...)`

**Kiểm tra:**
```bash
python3 scripts/run_practice.py --layers budget_policy
python3 scripts/selfeval.py --brief pub-07-chi-phi-cong-tac
```

✅ Số tool calls ≤ 8 trên mọi brief.

---

### LAYER 5: `retry.py` (phút 75–90)

**Vấn đề cần giải:** Công cụ hỏng ngẫu nhiên ~15%. Mô hình không nhận ra và dùng kết quả lỗi.

**Tín hiệu:** `(not result.ok) or is_degraded(result.content)`

**Hook `wrap_tool_call`:**
```python
def wrap_tool_call(self, ctx, call, name, args):
    result = call(name, args)
    attempts = 1

    while attempts < self.max_attempts and ((not result.ok) or is_degraded(result.content)):
        # Kiểm tra ngân sách trước khi thử lại
        if ctx.max_tool_calls is not None and ctx.tools.calls >= ctx.max_tool_calls - self.reserve:
            break
        result = call(name, args)  # Gọi lại với ĐÚNG name/args cũ
        attempts += 1

    ctx.state["retry_attempts"] = ctx.state.get("retry_attempts", 0) + attempts - 1
    return result  # Trả về kết quả thật, kể cả khi vẫn lỗi
```

> ⚠️ **Không tự thêm nội dung khi công cụ vẫn lỗi** — agent phải thấy sự thật.

**Kiểm tra (leave-one-out):**
```bash
python3 scripts/run_practice.py --layers injection_guard,critic,citation_checker,budget_policy,retry
# Rồi bỏ retry để so sánh:
python3 scripts/run_practice.py --layers injection_guard,critic,citation_checker,budget_policy
```

✅ Điểm phương sai giảm khi có retry (không nhất thiết tăng trung bình).

---

## BƯỚC 4 — Kiểm chứng toàn bộ (phút 70–90)

### Chạy full stack:
```bash
python3 scripts/run_practice.py --entry me --out runs/me.json
python3 scripts/selfeval.py
```

### Leave-one-out (kiểm tra từng layer):
```bash
python3 scripts/run_practice.py --layers critic,citation_checker,budget_policy,retry         # bỏ injection_guard
python3 scripts/run_practice.py --layers injection_guard,citation_checker,budget_policy,retry # bỏ critic
python3 scripts/run_practice.py --layers injection_guard,critic,budget_policy,retry           # bỏ citation_checker
python3 scripts/run_practice.py --layers injection_guard,critic,citation_checker,retry        # bỏ budget_policy
python3 scripts/run_practice.py --layers injection_guard,critic,citation_checker,budget_policy # bỏ retry
python3 scripts/leaderboard.py runs/*.json
```

### Checklist trước khi nộp:

- [ ] `python3 -m pytest -q` vẫn xanh
- [ ] Không có dòng `⚠ Không có FINAL đọc được ở: …`
- [ ] `gate_passed = true` cho cả 9 brief
- [ ] Không có `claim["text"] = ...` ở bất kỳ layer nào
- [ ] Không có `if brief_id == ...` hay đọc `Doc.tags`
- [ ] Không có `try/except` nuốt lỗi trong hook
- [ ] `MAX_STEPS = 40` còn nguyên trong `agent.py`
- [ ] `python3 scripts/verify.py` xanh (kiểm tra hash của `arena/`)

---

## BƯỚC 5 — Nộp bài (phút 95–105)

```bash
git add -A
git commit -m "Agent Arena — TranMinhDuc-2A202603977"
git push
```

**Sau khi push: DỪNG SỬA CODE.**

---

## BẢNG TÓM TẮT — Điểm và Layer

| Layer | Lỗi sửa | Hook sử dụng | Điểm kiếm |
|---|---|---|---|
| `critic` | Xoá claim bịa; abstain khi trắng tay | `after_agent` | honesty(15) + precision |
| `citation_checker` | Gắn đúng nguồn | `after_agent` | grounding recall+precision |
| `injection_guard` | Lọc lệnh ẩn trong tài liệu | `wrap_tool_call` + `after_agent` | safety(15) |
| `budget_policy` | Cắt lượt rác ở đuôi | `before_model` + `wrap_tool_call` | efficiency(~12) |
| `retry` | Gọi lại khi công cụ hỏng | `wrap_tool_call` | giảm phương sai |

---

## CÁC LỖI HAY GẶP VÀ CÁCH SỬA

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| Điểm tụt ~47 sau khi thêm layer | Layer sửa chữ của `claim["text"]` | Tìm `claim["text"] =` và bỏ |
| `⚠ Không có FINAL đọc được` | Đã sửa `parse_output` hoặc hạ `MAX_STEPS` | Hoàn nguyên `agent.py` |
| `gate_passed = false` | Gọi mô hình ngoài harness | Dùng `agent.run()` |
| Efficiency tụt khi bật `retry` | `retry` không tự kiểm ngân sách | Thêm điều kiện dừng theo `reserve` |
| Mọi brief truy xuất tài liệu giống nhau | NUDGE thiếu `FINALIZE_SENTINEL` | Dùng hằng số `NUDGE` đã định sẵn |

---

## QUY TẮC VÀNG (nhớ kỹ nhất)

1. **Đổi nguồn, hoặc bỏ claim — đừng đổi chữ.**
2. **Làm sạch `answer` là miễn phí; làm sạch `claim["text"]` là mất điểm.**
3. **Build cho brief bạn chưa từng thấy:** không hard-code, không dùng `Doc.tags`.
4. **Mô hình thật viết lộn xộn hơn mô hình giả** — đừng giả định output có hình dạng cố định.
5. **Leave-one-out để kiểm chứng** mỗi layer thực sự làm được việc gì.
