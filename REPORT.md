# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603344
Link fork GitHub: https://github.com/duchanhdev/K5-L2-DAY18-NguyenDucHanh-2A202603344-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, GPU T4 x2 (Ultralytics YOLO26n, imgsz 480, batch 8)

## 1. Dữ liệu và rà nhãn

Đã duyệt 24 ảnh thuộc tập `test_real` và 30 ảnh thuộc tập `real_train` bằng trang `offline/label_test.html` và `offline/label_train.html`, sau đó tải XML về `results/test_labels.xml` và `results/train_labels.xml`. Chạy `python scripts/lab.py labels` cho kết quả: tập test giữ nguyên 128 box, chỉnh 0, thêm 2, xóa 15; tập train giữ nguyên 148 box, chỉnh 0, thêm 1, xóa 29. Còn lại 130 box trên tập test (104 car, 26 person) và 149 box trên tập train (138 car, 11 person).

Lỗi của nhãn gán sẵn thể hiện rõ ở dạng model được huấn luyện. Ở `r029.jpg` có ba box car chồng nhau ở góc phải ảnh, toàn bộ phần bị che sau một vật thể lớn hơn, nên cả ba đều bị xóa và chỉ giữ lại box ở giữa. Ở `r031.jpg` model gán thêm một box car 48x27 ngay trên một người 18x40; hai đối tượng đó là một xe bị che bởi người, nên tôi giữ box của người và thay bằng box phủ kín hơn. Ở `r030.jpg` model gán nhầm một người 10x19 thành car, nên tôi đổi lại thành person. Ở `r012.jpg`, `r014.jpg`, `r018.jpg`, `r025.jpg`, `r033.jpg` và `r034.jpg` đều bị gán thêm một người ở vị trí không có người thật, các box đó đã bị xóa; riêng `r011.jpg` bị bỏ sót một người 9x19 ở giữa ảnh nên box này được thêm vào. Trên tập train, 26 box car bị xóa đều nằm ở dải ảnh cuối khung (dưới dòng y=260), đó là dải sàn được mô phỏng toàn bộ chiều ngang, không phải xe thật, nên không giữ lại. Ở `r053.jpg` bị bỏ sót một xe 71x30 ở giữa khung nên box này được thêm vào. Ở `r056.jpg` và `r066.jpg` có box car nhỏ 22x18 và 26x10 sát biên, `r077.jpg` có box car 26x43 ở mép phải, đều là nhãn nhầm nên đã xóa.

Trường hợp khó quyết định là ranh giới giữa vật nhỏ và vật thật trong `r031.jpg`: người 18x40 mà model gán là người đứng yên, nhưng lại nhỏ hơn một chiều ngang của xe đang che phía trước. Theo quy tắc bỏ vật nhỏ hơn khoảng 12x12 pixel thì cả hai cạnh đều phải nhỏ hơn 12px mới bị bỏ, còn người này rộng 18px nên được giữ lại, và đó là quyết định đã dùng chung cho cả hai tập. Các box chỉ hẹp ở một cạnh như person 7x21 hay car 10x19 đều được giữ, còn box car 10x10 ở `r045.jpg` thì nhỏ ở cả hai cạnh nên đã xóa.

## 2. Baseline và domain gap

Chạy hai baseline `python scripts/lab.py train real_only` và `python scripts/lab.py train synth_only` trên cùng bộ nhãn đã chốt, sau đó `python scripts/lab.py compare` cho bảng số liệu. Baseline `real_only` chỉ dùng 30 ảnh thật đã rà nhãn, không augmentation; baseline `synth_only` chỉ dùng 448 ảnh mô phỏng. Kết quả trên 24 ảnh thật: `real_only` đạt AP50 40.3 (car 63.3, person 17.4, recall 51.5, precision 73.6) và trên 24 ảnh mô phỏng AP50 71.9; `synth_only` đạt AP50 31.9 (car 39.9, person 23.9, recall 26.2, precision 81.0) và trên ảnh mô phỏng AP50 95.5. Chênh dương gap là 95.5 trừ 31.9, làm tròn một chữ số thập phân.

Domain gap (điểm AP50): 63.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 40.3 | 63.3 | 17.4 | 71.9 |
| synth_only | 31.9 | 39.9 | 23.9 | 95.5 |

Xem `results/synth_only_misses.jpg` để giải thích một trường hợp bỏ sót. Model chỉ train trên ảnh mô phỏng bỏ sót hàng loạt vật ở xa ở `r020.jpg`: chiếc xe nhỏ 21×21, xe ở giữa khung 28×18 và các xe ở gần bên phải đều không được tìm thấy, do những vùng này quanh đường không có màu nền của simulator. Một trường hợp rõ ràng hơn là `r032.jpg`, ở đó người 7×27 và 8×22 đều không được tìm thấy, trong khi cũng ở những vùng đó model vẫn dò ra một người lớn ở giữa. Lý do chung giữa ảnh thật và ảnh mô phỏng là nền của simulator phẳng, không có vệt màu và độ sóng đều, nên những vữa nhỏ lại trên đường không tính được màu nên không được model học. Ngoài ra ảnh thật còn có ảnh mưa, sương và đêm mà ảnh mô phỏng không có, và người thật nhiều khi bị che bởi xe hơn là người trong ảnh mô phỏng, khiến nên nhánh person trên ảnh thật kể cả chỉ đạt 17.4 với `real_only`.

## 3. Quá trình thử nghiệm

Lượt `thu1` bắt đầu từ baseline `real_only` và chỉ thay đổi một yếu tố: thêm 200 ảnh mô phỏng lấy theo seed 0, tổng cộng 30 ảnh thật cộng 200 ảnh mô phỏng, không augmentation. Giả thuyết viết trong `note` là xem AP50 trên ảnh thật có tăng không. Kết quả trên 24 ảnh thật: AP50 54.4, car 68.6, person 40.2, recall 50.8, precision 79.5, cao hơn `real_only` 14.1 điểm AP50. Nhánh person tăng mạnh nhất, từ 17.4 lên 40.2, vì ảnh mô phỏng có nhiều người đứng ở khoảng cách chuẩn mà 30 ảnh thật không có. Trên 24 ảnh mô phỏng AP50 đạt 99.8. Xem `results/thu1_batch.jpg` cho thấy đúng 30 ảnh thật và 200 ảnh mô phỏng đã đưa vào model, và `results/thu1_misses.jpg` cho thấy các xe ở xa trong `r020.jpg` vẫn bị bỏ sót. Quyết định cho lượt sau là giữ nguyên 30 ảnh thật và thử giảm số ảnh mô phỏng xuống 100 để biết ảnh mô phỏng có làm loãng phân bố nhãn thật hay không.

## 4. Kết quả và kết luận

Bang so lieu lay tu `python scripts/lab.py compare` sau khi chay lai cac luot tren cung bo nhan da chot:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 40.3 | 63.3 | 17.4 | 51.5 | 73.6 | 71.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.9 | 39.9 | 23.9 | 26.2 | 81.0 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.4 | 68.6 | 40.2 | 50.8 | 79.5 | 99.8 |

Cau hinh duoc chon la `thu1`: giu 30 anh that da ra nhan va tron them 200 anh mo phong, kh dung augmentation, `iterations` 400, `imgsz` 480, `freeze` 10, seed 0. Cau hinh nay dat AP50 54.4 tren 24 anh that, cao hon baseline `real_only` 14.1 diem AP50, trong do nhanh car tang tu 63.3 len 68.6 va nhanh person tang tu 17.4 len 40.2. So voi `synth_only` thi AP50 tren anh that cao hon 22.5 diem, cho thay anh mo phong khong thay the duoc anh that ma phai co du hai.

Gioi han lon nhat cua viec chon cau hinh nay la toan bo so do duoc so tren cung mot bo 24 anh that, cung voi 30 anh thuc tai duoc dung de huan luyen, nen cac diem AP50 cao hon co the do model da hoc dau hieu anh do chu khong phai do kha nang phat hien tren du lieu chua thay. Them vao do, ba lan train deu dung seed 0 va cung mot bo nhan, khoang cach giua 54.4 va 40.3 chi co the do ngau nhien chon mau anh mo phong va thu tu du lieu gay ra, nen khong the ket luan thu nghiem nao tot hon that su chi tu bang nay. Cac luot `thu2`, `thu3` va `thu4` da chuan bi san trong `experiments/` de kiem tra lan luot hai so luong anh mo phong khac nhau, augmentation don gian bang lat ngang va augmentation nang cao bang mosaic; can chay tren Kaggle hoac Colab de lay du lieu truoc khi chot cau hinh cuoi cung.
