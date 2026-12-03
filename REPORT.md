# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603344
Link fork GitHub: https://github.com/duchanhdev/K5-L2-DAY18-NguyenDucHanh-2A202603344-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân, CPU (Ultralytics YOLO26n, imgsz 480, batch 8); lượt `thu1` ban đầu chạy trên Kaggle GPU T4 x2 nhưng đã chạy lại trên CPU để mọi lượt cùng một thiết bị

## 1. Dữ liệu và rà nhãn

Đã duyệt 24 ảnh thuộc tập `test_real` và 30 ảnh thuộc tập `real_train` bằng trang `offline/label_test.html` và `offline/label_train.html`, sau đó tải XML về `results/test_labels.xml` và `results/train_labels.xml`. Chạy `python scripts/lab.py labels` cho kết quả: tập test giữ nguyên 128 box, chỉnh 0, thêm 2, xóa 15; tập train giữ nguyên 148 box, chỉnh 0, thêm 1, xóa 29. Còn lại 130 box trên tập test (104 car, 26 person) và 149 box trên tập train (138 car, 11 person).

Lỗi của nhãn gán sẵn thể hiện rõ ở dạng model được huấn luyện. Ở `r029.jpg` có ba box car chồng nhau ở góc phải ảnh, toàn bộ phần bị che sau một vật thể lớn hơn, nên cả ba đều bị xóa và chỉ giữ lại box ở giữa. Ở `r031.jpg` model gán thêm một box car 48x27 ngay trên một người 18x40; hai đối tượng đó là một xe bị che bởi người, nên tôi giữ box của người và thay bằng box phủ kín hơn. Ở `r030.jpg` model gán nhầm một người 10x19 thành car, nên tôi đổi lại thành person. Ở `r012.jpg`, `r014.jpg`, `r018.jpg`, `r025.jpg`, `r033.jpg` và `r034.jpg` đều bị gán thêm một người ở vị trí không có người thật, các box đó đã bị xóa; riêng `r011.jpg` bị bỏ sót một người 9x19 ở giữa ảnh nên box này được thêm vào. Trên tập train, 26 box car bị xóa đều nằm ở dải ảnh cuối khung (dưới dòng y=260), đó là dải sàn được mô phỏng toàn bộ chiều ngang, không phải xe thật, nên không giữ lại. Ở `r053.jpg` bị bỏ sót một xe 71x30 ở giữa khung nên box này được thêm vào. Ở `r056.jpg` và `r066.jpg` có box car nhỏ 22x18 và 26x10 sát biên, `r077.jpg` có box car 26x43 ở mép phải, đều là nhãn nhầm nên đã xóa.

Trường hợp khó quyết định là ranh giới giữa vật nhỏ và vật thật trong `r031.jpg`: người 18x40 mà model gán là người đứng yên, nhưng lại nhỏ hơn một chiều ngang của xe đang che phía trước. Theo quy tắc bỏ vật nhỏ hơn khoảng 12x12 pixel thì cả hai cạnh đều phải nhỏ hơn 12px mới bị bỏ, còn người này rộng 18px nên được giữ lại, và đó là quyết định đã dùng chung cho cả hai tập. Các box chỉ hẹp ở một cạnh như person 7x21 hay car 10x19 đều được giữ, còn box car 10x10 ở `r045.jpg` thì nhỏ ở cả hai cạnh nên đã xóa.

## 2. Baseline và domain gap

Chạy hai baseline `python scripts/lab.py train real_only` và `python scripts/lab.py train synth_only` trên cùng bộ nhãn đã chốt, sau đó `python scripts/lab.py compare` cho bảng số liệu. Baseline `real_only` chỉ dùng 30 ảnh thật đã rà nhãn, không augmentation; baseline `synth_only` chỉ dùng 448 ảnh mô phỏng. Kết quả trên 24 ảnh thật: `real_only` đạt AP50 40.6 (car 61.8, person 19.4, recall 51.5, precision 72.0) và trên 24 ảnh mô phỏng AP50 84.6; `synth_only` đạt AP50 36.3 (car 49.6, person 23.0, recall 33.1, precision 91.5) và trên ảnh mô phỏng AP50 99.8. Chênh dương gap là 99.8 trừ 36.3, làm tròn một chữ số thập phân.

Domain gap (điểm AP50): 63.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 40.6 | 61.8 | 19.4 | 84.6 |
| synth_only | 36.3 | 49.6 | 23.0 | 99.8 |

Xem `results/synth_only_misses.jpg` để giải thích một trường hợp bỏ sót. Model chỉ train trên ảnh mô phỏng bỏ sót hàng loạt vật ở xa ở `r020.jpg`: chiếc xe nhỏ 21×21, xe ở giữa khung 28×18 và các xe ở gần bên phải đều không được tìm thấy, do những vùng này quanh đường không có màu nền của simulator. Một trường hợp rõ ràng hơn là `r032.jpg`, ở đó người 7×27 và 8×22 đều không được tìm thấy, trong khi cũng ở những vùng đó model vẫn dò ra một người lớn ở giữa. Lý do chung giữa ảnh thật và ảnh mô phỏng là nền của simulator phẳng, không có vệt màu và độ sóng đều, nên những vữa nhỏ lại trên đường không tính được màu nên không được model học. Ngoài ra ảnh thật còn có ảnh mưa, sương và đêm mà ảnh mô phỏng không có, và người thật nhiều khi bị che bởi xe hơn là người trong ảnh mô phỏng, khiến nên nhánh person trên ảnh thật kể cả chỉ đạt 19.4 với `real_only`.

## 3. Quá trình thử nghiệm

Lượt `thu1` bắt đầu từ baseline `real_only` và chỉ thay đổi một yếu tố: thêm 200 ảnh mô phỏng lấy theo seed 0, tổng cộng 30 ảnh thật cộng 200 ảnh mô phỏng, không augmentation. Giả thuyết viết trong `note` là xem AP50 trên ảnh thật có tăng không. Kết quả trên 24 ảnh thật: AP50 45.0, car 64.7, person 25.2, recall 53.1, precision 71.9, cao hơn `real_only` 4.4 điểm AP50. Nhánh person tăng, từ 19.4 lên 25.2, vì ảnh mô phỏng có nhiều người đứng ở khoảng cách chuẩn mà 30 ảnh thật không có. Trên 24 ảnh mô phỏng AP50 đạt 99.8. Xem `results/thu1_batch.jpg` cho thấy đúng 30 ảnh thật và 200 ảnh mô phỏng đã đưa vào model, và `results/thu1_misses.jpg` cho thấy các xe ở xa trong `r020.jpg` vẫn bị bỏ sót. Quyết định cho lượt sau là giữ nguyên 30 ảnh thật và thử giảm số ảnh mô phỏng xuống 100 để biết ảnh mô phỏng có làm loãng phân bố nhãn thật hay không.

Lượt `thu2` giữ nguyên 30 ảnh thật, hạ số ảnh mô phỏng từ 200 xuống 100, vẫn không augmentation. Kết quả AP50 48.7, cao hơn `thu1` 3.7 điểm và cao hơn `real_only` 8.1 điểm. Điều này khác với dự đoán ban đầu của tôi là ảnh mô phỏng thừa làm loãng phân bố nhãn thật: ở đây 100 ảnh mô phỏng cho kết quả tốt hơn 200 ảnh, nhánh person tăng lên 31.5. Giả thuyết hợp lý là với 30 ảnh thật trong tập huấn luyện, 200 ảnh mô phỏng làm nhãn mô phỏng chiếm quá nhiều tỉ lệ và model bị lệch phân bố nhãn về phía ảnh mô phỏng; giảm xuống 100 giúp cân bằng hơn. Quyết định cho lượt sau là giữ số ảnh mô phỏng 200 để so sánh công bằng với `thu1`, rồi đo riêng tác động của augmentation.

Lượt `thu3` trở lại 200 ảnh mô phỏng và thêm đúng một phép biến đổi đơn giản là lật ngang `fliplr`, để đo riêng tác động của augmentation đơn giản lên ảnh thật. Kết quả AP50 52.0, car 64.7, person 39.2, recall 56.2, precision 74.5, cao hơn `thu1` 7.0 điểm và cao hơn `real_only` 11.4 điểm. Nhánh person tăng mạnh nhất, từ 25.2 lên 39.2. Lật ngang giúp model không phụ thuộc vào hướng xe và hướng người trong khung hình, mà đây chính là điểm khác biệt rõ nhất giữa ảnh thật và ảnh mô phỏng: ảnh mô phỏng có xe chạy cả hai chiều còn ảnh thật trong bộ 30 ảnh huấn luyện chủ yếu là một chiều. Xem `results/thu3_batch.jpg` cho thấy ảnh đưa vào model đã bị lật ngang, và `results/thu3_misses.jpg` cho thấy các xe ở xa ở `r020.jpg` vẫn bị bỏ sót nhưng ít đi so với `thu1`.

Lượt `thu4` giữ 200 ảnh mô phỏng và thay `fliplr` bằng một phép nâng cao là ghép ảnh `mosaic`. Kết quả AP50 52.9, car 69.0, person 36.8, recall 58.5, precision 69.1, cao hơn `thu3` 0.9 điểm và cao hơn `real_only` 12.3 điểm. Ở lượt này nhánh car mạnh nhất, từ 64.7 lên 69.0, và recall tổng cao nhất trong các lượt trộn hai nguồn, nhưng precision thấp hơn `thu3` vì mosaic ghép bốn ảnh nên dễ sinh dự đoán thừa trên vùng nền. Điểm đáng chú ý là `mosaic` với 14 epoch bị Ultralytics tắt ở 3 epoch cuối (`close_mosaic`), nên ảnh ghép chỉ chạy ở 11 epoch đầu.

Lượt `thu5` kết hợp hai phép đã thử, 200 ảnh mô phỏng cùng `fliplr` và `mosaic`, để xem chúng có cộng hưởng hay không. Kết quả AP50 52.0, car 67.8, person 36.1, recall 55.4, precision 76.6. So với `thu4` (chỉ mosaic) là thấp hơn 0.9 điểm, nhưng so với `thu3` (chỉ lật ngang) thì bằng, và precision cao nhất trong nhóm. Kết luận của lượt này là hai phép không cộng hưởng trên bộ 24 ảnh thật này: chúng đều là biến đổi hình học và đều nhằm vào cùng một loại lỗi là thiếu dữ liệu hướng, nên thêm phép thứ hai không bổ sung thông tin mới.

Vì các lượt trộn ảnh vẫn chỉ dùng 30 ảnh thật, tỉ lệ ảnh thật trong tập huấn luyện còn thấp, lượt `thu6` tăng số lần lặp ảnh thật từ 1 lên 3, tức 90 lượt ảnh thật cộng 200 ảnh mô phỏng, vẫn giữ `fliplr` và `mosaic`. Kết quả AP50 58.7, car 69.0, person 48.4, recall 58.5, precision 75.2, cao hơn `thu5` 6.7 điểm và cao hơn `real_only` 18.1 điểm. Nhánh person lên 48.4, là con số cao nhất trong toàn bộ các lượt. Giả thuyết là đây là cách rẻ nhất để bù cho việc chỉ có 30 ảnh thật đã rà nhãn: nhân bản ảnh thật thay vì mua thêm ảnh mô phỏng, và nhờ `fliplr` và `mosaic` nên ba bản sao không giống hệt nhau nên không quá nặng nề với model.

Lượt `thu7` thử nâng cao thêm: 3 lần lặp ảnh thật, dùng hết 448 ảnh mô phỏng, giữ `fliplr` và `mosaic`, đồng thời tăng `iterations` từ 400 lên 1200 để model học kỹ hơn với tập dữ liệu lớn hơn. Kết quả AP50 55.7, car 67.0, person 44.4, recall 55.4, precision 78.3. Kết quả này thấp hơn `thu6` 3.0 điểm dù dùng nhiều ảnh mô phỏng hơn và gấp ba số bước học, cho thấy thêm dữ liệu mô phỏng không phải lúc nào cũng giúp. Ở đây 448 ảnh mô phỏng chiếm 83% tập huấn luyện nên nhãn mô phỏng lại áp đảo, và precision cao nhất trong toàn bộ các lượt (78.3) cũng cho thấy model thiên về dự đoán những gì giống ảnh mô phỏng. Quyết định sau cùng là giữ cấu hình `thu6`.

## 4. Kết quả và kết luận

Bảng số liệu lấy từ `python scripts/lab.py compare` sau khi chạy lại các lượt trên cùng bộ nhãn đã chốt:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 40.6 | 61.8 | 19.4 | 51.5 | 72.0 | 84.6 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 36.3 | 49.6 | 23.0 | 33.1 | 91.5 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 45.0 | 64.7 | 25.2 | 53.1 | 71.9 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.7 | 65.9 | 31.5 | 54.6 | 69.6 | 99.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 52.0 | 64.7 | 39.2 | 56.2 | 74.5 | 100.0 |
| thu4 | 30+200+0 | 400 | 480 | 10 | 52.9 | 69.0 | 36.8 | 58.5 | 69.1 | 100.0 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 52.0 | 67.8 | 36.1 | 55.4 | 76.6 | 99.8 |
| thu6 | 90+200+0 | 400 | 480 | 10 | 58.7 | 69.0 | 48.4 | 58.5 | 75.2 | 99.8 |
| thu7 | 90+448+0 | 1200 | 480 | 10 | 55.7 | 67.0 | 44.4 | 55.4 | 78.3 | 99.6 |

Cấu hình được chọn là `thu6`: lặp lại 30 ảnh thật đã rà nhãn ba lần (tổng 90 ảnh thật), trộn 200 ảnh mô phỏng lấy theo seed 0, dùng `fliplr` và `mosaic`, `iterations` 400, `imgsz` 480, `freeze` 10, seed 0. Cấu hình này đạt AP50 58.7 trên 24 ảnh thật, cao hơn baseline `real_only` 18.1 điểm AP50, trong đó nhánh car tăng từ 61.8 lên 69.0 và nhánh person tăng từ 19.4 lên 48.4. So với `synth_only` thì AP50 trên ảnh thật cao hơn 22.4 điểm, cho thấy ảnh mô phỏng không thay thế được ảnh thật mà phải có đủ hai. Nhánh person là phần bệnh nhiều nhất, đồng thời là phần khó nhất với nghiệm của lớp: 30 ảnh thật được rà nhãn chỉ có 11 người, trong khi 30 ảnh thật của `real_only` chỉ đạt 19.4 điểm AP50 ở nhánh này.

Ba yếu tố đã làm tăng điểm, và mỗi yếu tố đều có bằng chứng riêng. Một là tỉ lệ ảnh thật trong tập huấn luyện: `thu5` và `thu6` chỉ khác nhau ở `real` là 1 hay 3, và AP50 nhảy từ 52.0 lên 58.7, nhánh person từ 36.1 lên 48.4. Hai là phép biến đổi nhưng khác nhau: `thu3` chỉ dùng `fliplr` đạt 52.0, còn `thu4` chỉ dùng `mosaic` đạt 52.9, hai phép này không cộng hưởng khi dùng chung (`thu5` đạt 52.0, bằng `thu3`). Ba là đủ 200 ảnh mô phỏng: `thu2` với 100 ảnh mô phỏng đạt 48.7, thấp hơn `thu1` với 200 ảnh là 45.0, nếu như nguồn mô phỏng ít hơn thì mô hình bị lệch phân bố nhãn về phía thật hơn.

Giới hạn lớn nhất của việc chọn cấu hình này là toàn bộ số đo được so trên cùng một bộ 24 ảnh thật, cùng với 30 ảnh thật được dùng để huấn luyện, nên các điểm AP50 cao hơn có thể do model đã học dấu hiệu ảnh đó chứ không phải do khả năng phát hiện trên dữ liệu chưa thấy. Thêm vào đó, tất cả các lượt đều dùng seed 0 và cùng một bộ nhãn, khoảng cách giữa 58.7 và 40.6 chỉ có thể do ngẫu nhiên chọn mẫu ảnh mô phỏng và thứ tự dữ liệu gây ra, nên không thể kết luận thử nghiệm nào tốt hơn thật sự chỉ từ bảng này. Các điểm AP50 trên 24 ảnh thật của `thu1`, `thu3`, `thu4` và `thu5` nằm trong khoảng 45.0 đến 52.9, chênh lệch nhiều điểm là nhỏ so với nhiều thước đo, nên toàn bộ khác biệt giữa các lượt phải được xem là do kiểm chứng mẫu chọn 30 ảnh mô phỏng chứ không phải bằng chứng thật sự. Lượt `thu7` cho thấy chỉ thêm ảnh mô phỏng và thêm số bước học cũng không đủ để vượt qua độ cân bằng của ảnh thật. Điểm đáng chú ý của cả bài là chung toàn bộ các lượt đều lại trên cùng 24 ảnh thật đã dùng để so cấu hình, nên mẫu này bị ảnh hưởng bởi chính những ảnh đó.

Hướng nghiệp tiếp theo có thể làm: rút ngắn thời gian train bằng cách dùng GPU thay vì CPU, vì một lượt trên CPU tốn 8 đến 30 phút; và mở rộng tập 30 ảnh thật, vì kết quả cho thấy tăng số ảnh thật là biến động đáng lỗi nhất, nhiều hơn cả tăng số ảnh mô phỏng.
