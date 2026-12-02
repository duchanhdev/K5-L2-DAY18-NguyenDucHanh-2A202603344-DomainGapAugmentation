# Hướng dẫn train 3 lượt còn lại trên Kaggle

Bạn đã có `real_only`, `synth_only`, `thu1` từ lượt Kaggle trước. Cần chạy thêm 3 lượt:
`thu2` (100 ảnh mô phỏng), `thu3` (lật ngang), `thu4` (mosaic).

---

## Bước 1 · Push code lên fork (làm trên máy)

Ở thư mục repo trên máy:

```powershell
git add REPORT.md experiments results datasets scripts/augment.py
git status
git commit -m "Day 18: them cau hinh thu2 thu3 thu4 va ket qua train"
git push origin main
```

> `ket_qua.zip` đang nằm trong repo — **đừng add file đó**. Nếu nó đã được add, chạy `git rm --cached ket_qua.zip` rồi thêm vào `.gitignore`.

Sau khi push, vào GitHub kiểm tra `experiments/thu2.json`, `thu3.json`, `thu4.json` đã có trên fork.

---

## Bước 2 · Tạo notebook trên Kaggle

1. Vào [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook**.
2. **Settings** (biểu tượng bánh răng, góc phải):
   - *Accelerator* → **GPU T4 x2**
   - *Internet* → **Bật** (bắt buộc để `git clone`)
3. Nếu Kaggle yêu cầu xác minh số điện thoại → làm ngay, không làm sẽ không bật được GPU.

---

## Bước 3 · Import notebook

1. Tải `day18.ipynb` từ fork về máy (nút **Code → Download code** trên GitHub).
2. Kaggle: *File → Import Notebook* → chọn file vừa tải.
3. Mở ô đầu tiên (markdown) và ô `REPO_URL`, thay bằng URL fork của bạn:

```python
REPO_URL = "https://github.com/duchanhdev/K5-L2-DAY18-NguyenDucHanh-2A202603344-DomainGapAugmentation.git"
```

> Phải đúng fork của bạn, không phải repo gốc của lớp. Ô này có kiểm tra và sẽ báo lỗi nếu sai.

---

## Bước 4 · Chạy các ô

Chạy **theo thứ tự từ trên xuống**, đợi ô trước xong hãy chạy ô sau:

| Ô | Nội dung | Lưu ý |
|---|---|---|
| 1 | Khai báo `REPO_URL` | Sửa URL fork |
| 2 | Clone repo + cài thư viện + `doctor` | Lần đầu mất ~3–5 phút (tải YOLO26n) |
| 3–5 | Rà nhãn | Chạy ô 5 (`labels`) để xác nhận nhãn đúng |
| 7 | Baseline | **Đã có sẵn — không cần chạy lại** |
| 9 | Train thử nghiệm | Chạy 3 lần, xem bên dưới |
| 10 | `compare` | Chạy sau khi train xong |
| 12 | Đóng gói `ket_qua.zip` | Chạy **sau cùng** |

Sau ô 2, chạy:

```python
!git pull --ff-only
```

để lấy `experiments/thu2.json`, `thu3.json`, `thu4.json` vừa push (ô clone chỉ lấy code tại thời điểm clone).

---

## Bước 5 · Train 3 lượt (ô 9)

Ô 9 trong notebook mặc định chạy `thu1`. Sửa thành từng lượt một và **chạy ô 9 ba lần**:

**Lần 1 — `thu2`** (100 ảnh mô phỏng):

```python
ten_thu = "thu2"
cau_hinh = {
    "note": "Giam so luong anh mo phong tu 200 xuong 100 de kiem tra anh ao toi co lam anh that tot hon khong.",
    "real": 1,
    "synth": {"count": 100},
    "augment": {},
    "offline": {},
    "iterations": 400,
    "imgsz": 480,
    "freeze": 10,
}
```

**Lần 2 — `thu3`** (lật ngang — augmentation đơn giản):

```python
ten_thu = "thu3"
cau_hinh = {
    "note": "Them 200 anh mo phong va lat ngang de do rieng tac dong cua augmentation don gian len hinh anh that.",
    "real": 1,
    "synth": {"count": 200},
    "augment": {"fliplr": 1},
    "offline": {},
    "iterations": 400,
    "imgsz": 480,
    "freeze": 10,
}
```

**Lần 3 — `thu4`** (mosaic — augmentation nâng cao):

```python
ten_thu = "thu4"
cau_hinh = {
    "note": "Them 200 anh mo phong va dung mosaic de ghep anh, thu augmentation nang cao xem co vuot anh that hon khong.",
    "real": 1,
    "synth": {"count": 200},
    "augment": {"mosaic": 1},
    "offline": {},
    "iterations": 400,
    "imgsz": 480,
    "freeze": 10,
}
```

Phần `tep.write_text(...)` và `subprocess.run([... "train", ten_thu])` ở dưới ô giữ nguyên.

Mỗi lượt mất khoảng 1–2 phút. Nhìn dòng in ra để biết đã xong:

```
Train thu2: {'real': 30, 'synth': 100, 'augmented': 0} = 130 ảnh, 1 epoch, seed 0, thiết bị 0.
```

---

## Bước 6 · So sánh

```python
!python scripts/lab.py compare
```

Bảng phải có đủ 5 dòng: `real_only`, `synth_only`, `thu1`, `thu2`, `thu3`, `thu4`.

---

## Bước 7 · Tải kết quả về

Chạy ô 12 (đóng gói):

```python
!rm -f ../ket_qua.zip
!zip -qr ../ket_qua.zip results experiments datasets scripts/augment.py -x '*.cache'
```

Trên Kaggle:
- Bấm **Save & Run All** (hoặc chạy ô 12) để có output
- Sang tab **Output** bên phải → bấm làm mới → tải `ket_qua.zip`

---

## Bước 8 · Đưa kết quả về máy

Trên máy, ở thư mục repo:

```powershell
Expand-Archive -LiteralPath "$HOME/Downloads/ket_qua.zip" -DestinationPath . -Force
python scripts/lab.py compare
python scripts/lab.py check
```

Rồi báo tôi, tôi sẽ cập nhật mục 3 và mục 4 của `REPORT.md` với số liệu thật và chốt cấu hình.

---

## Xử lý sự cố

| Lỗi | Cách sửa |
|---|---|
| `Chưa cài ultralytics` | Ô 2 đã cài; kiểm tra Internet đã bật |
| `Kaggle báo lỗi CUDA no kernel image` | Đổi Accelerator sang **GPU T4 x2** (không dùng P100) |
| `git clone` lỗi | Bật *Internet* trong Settings |
| `Ảnh 24 ảnh thật` thiếu khi chạy `labels` | Chạy `!git pull --ff-only` sau ô 2 |
| `Thiếu ảnh hoặc nhãn trong datasets/` | Chạy lại ô 5 (`labels`) trước khi train |
| Hết bộ nhớ GPU | Dùng `imgsz: 480`, không tăng lên 640 |
| Notebook mất dữ liệu khi đóng | Luôn chạy ô 12 trước khi kết thúc phiên |
