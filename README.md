# editpath-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của **sửa KV cache sau khi sửa ngữ cảnh dài** và câu
hỏi: *phải phát lại (replay) những state nào, theo thứ tự nào, để generation
khớp tính lại toàn bộ — và sửa một phần thì được bao nhiêu?* Lấy cảm hứng từ
abstract của arXiv:2612.38268 — *Edit-Path Cache Repair for Long-Context
Editing* (Hanling Tian, Xuehao Cui, Kaishen Wang, Xiaolin Huang, Heng Huang,
nộp 23/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập hệ thống/số liệu của tác giả
> (EPCR đạt trung bình 94% agreement với full recomputation trên MQuAKE, giữ
> ở 31k token, nhanh hơn full recomputation 4,4–6,6 lần, mạnh cả phụ thuộc
> gần lẫn xa — là khẳng định của tác giả, chưa tái lập). Nó tự định nghĩa
> một mô hình tuyến tính nhỏ mà mọi đại lượng đều tính exact, để soi cơ chế
> residual causal staleness.

## Mô hình

- Sau một edit tại chỗ (fact đổi giá trị `delta`), có `n` state cache phía
  sau. State `i` attend tới văn bản đã sửa với trọng số `a[i]`, tới các
  state trước `j < i` với trọng số `w[i][j] >= 0` (DAG nhân quả).
  Generation đọc state `i` với trọng số `g[i]`.
- **Staleness** trước khi sửa: `s[i] = a[i]·delta + Σ_j w[i][j]·s[j]`;
  lỗi generation `E = Σ_i g[i]·s[i]`. Position repair (chỉ căn lại vị trí)
  không đổi `s` — đó là residual causal staleness trong mô hình này.
- **Replay** một tập state theo một thứ tự: khi phát lại `i`, hạng trực tiếp
  `a[i]·delta` thành tươi (0), nhưng `i` mã hoá lại residual mà các tiền
  nhiệm còn mang *tại thời điểm đó*: `r[i] = Σ_j w[i][j]·current[j]`.
  State không sửa giữ `r[i] = s[i]`. Thứ tự vì thế quan trọng: phát lại
  trước tiền nhiệm còn stale là tự nhiễm lại.
- Chiến lược đối chiếu: position-only (không sửa), selective theo điểm
  `a`/`g`/`g·a`/`g·s`, greedy marginal exact, tối ưu liệt kê toàn bộ tập con
  dưới ngân sách, cửa sổ "edit chạm tới + generation đọc", bao đóng nhân quả
  (edit path: entry + cửa sổ + mọi tiền nhiệm stale của chúng), full
  recomputation; ba loại edit insertion/deletion/replacement; phân bổ ngân
  sách sửa cho nhiều edit bằng DP.

## Phát hiện chính (benchmark 8 bảng, `benchmarks/bench.py`)

1. **Sửa một phần chuỗi nhân quả mua đúng bằng 0.** Chuỗi `w=1/2`, `a` chỉ ở
   entry, generation chỉ đọc state cuối: *mọi* tập con thực sự (kiểm chứng
   liệt kê toàn bộ ở `n<=5`, tiền tố/hậu tố ở `n` tới 16) để lỗi nguyên vẹn
   từng phân số; chỉ sửa trọn đường nhân quả mới về 0. Lợi ích sửa chữa là
   conjunctive theo đường, không cộng dồn theo state.
2. **Sửa phải trúng nơi fact được tiêu thụ và được đọc.** Consumer ở khoảng
   cách `d=1..16` tự attend fact (`a=1/2`) và được đọc: sửa entry đơn độc
   không đổi lỗi (0,5000 mọi `d`), sửa đúng consumer về 0 mọi `d`. Gần/xa
   không quan trọng; đúng state mới quan trọng.
3. **Thứ tự nhân quả là tối ưu, thứ tự ngược là tệ nhất.** Cùng tập edit
   path, liệt kê mọi hoán vị: nhân quả cho lỗi 0, ngược cho lỗi lớn nhất
   (seed 0: 0,1061 so err0 0,4395; chỉ 420/5040 thứ tự đạt tối ưu; seed 2:
   4/120). Thứ tự ngược có công thức đóng: chỉ xoá được hạng trực tiếp
   `Σ g[i]·a[i]·delta`. Census tập con × mọi thứ tự xác nhận thứ tự nhân quả
   không thua thứ tự nào ở cùng ngân sách.
4. **Điểm chọn selective đúng là `g·a`, không phải `a` hay `g·s`.** Census
   40 instance lưới `n=9`: ngân sách 2, lỗi trung bình tối ưu 0,4400,
   greedy marginal 0,4400 (tối ưu 40/40), `g·a` 0,4413 (39/40), `g·s`
   0,4554 (31/40), chỉ `a` 0,5492 (4/40), chỉ `g` 0,5897 (8/40). Chọn theo
   "state stale nhất" hay "attend fact mạnh nhất" đều sửa nhầm chỗ generation
   không đọc; tích hai kênh vào/ra mới là tín hiệu.
5. **Ngưỡng attention có vách đá với attention khuếch tán.** 16 state mỗi
   state `a=1/16`: ngưỡng `tau=1/32` sửa cả 16 (lỗi 0), `tau=1/16` sửa 0
   state (lỗi nguyên 0,0625) — không có vùng giữa. Cùng tổng attention dồn
   vào một state thì ngưỡng nào cũng sửa đúng 1 state và hết lỗi.
6. **Cửa sổ đọc+chạm chưa đủ exact; bao đóng nhân quả mới đủ — và chi phí
   của nó không phụ thuộc độ dài ngữ cảnh khi attention có cấu trúc cửa
   sổ.** Instance lưới: cửa sổ 4–5 state để residual 0,047–0,192, bao đóng
   7–8 state về 0. Attention dạng block (chuỗi trong block 4): edit path cố
   định 5 state khi ngữ cảnh 16→1024, tốc độ so full 3,2×→204,8×, lỗi 0.
   Ngược lại chuỗi nhân quả xuyên suốt thì bao đóng = toàn bộ ngữ cảnh:
   không có speedup nào.
7. **Loại edit đổi cả độ lớn lỗi lẫn cấu trúc chi phí.** Replacement
   (`delta=-2`) lỗi gấp đôi insertion/deletion (`|delta|=1`) nhưng không tốn
   căn lại vị trí; insertion/deletion tốn realign toàn bộ phía sau. Khi bao
   đóng = toàn bộ ngữ cảnh, EPCR+realign (32) còn đắt hơn full (16); khi
   attention cửa sổ (ngữ cảnh 64, path 5, realign 1/16/state) tổng chi phí
   insertion 9,00 / replacement 5,00 so full 64.
8. **Ngân sách tới 10% residual và phân bổ nhiều edit.** `n=8`, 20 instance:
   ngân sách tối thiểu trung bình tối ưu 5,40 / greedy 5,45 / `g·s` 5,70.
   DP phân bổ ngân sách cho 3 edit thắng chia đều (ngân sách 6: 1,5416 với
   split (3,1,2) so 1,5625; ngân sách 9: 1,1433 split (3,1,5) so 1,1692) —
   edit khó hơn đáng nhận phần lớn hơn hẳn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 benchmarks/bench.py             # 8 bảng, ~30 giây
```

## English summary

Exact rational toy model of edited KV-cache repair, inspired only by the
abstract of arXiv:2612.38268 (authors' system and numbers not reproduced).
Downstream states carry staleness `s[i] = a[i]·delta + Σ w[i][j]·s[j]`;
replaying a state freshens its direct term but re-encodes whatever residual
its predecessors still hold, so order matters. Findings: partial repair of
a causal chain buys exactly nothing (only the full causal path reaches
zero); repair must land where the fact is consumed and read, at any
distance; causal order is optimal and reverse order worst, with a closed
form; the right selective score is `g·a` (entry×exit channels), not `a`,
`g`, or `g·s`; attention thresholds cliff on diffuse attention; read+reached
windows leave a boundary residual while the causal closure is exact and
stays bounded as context grows under windowed attention; edit type changes
both error magnitude and cost structure; DP budget allocation across edits
beats even splits.

## Giấy phép

MIT — xem `LICENSE`.
