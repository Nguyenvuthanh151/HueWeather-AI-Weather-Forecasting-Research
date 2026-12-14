# Gói bàn giao báo cáo khoa học Huế CNN-LSTM

Gói này gồm báo cáo LaTeX đã kiểm tra lần cuối, PDF đã biên dịch, hình ảnh đi kèm và mã nguồn dự án gốc.

## Cấu trúc

- `report_latex/Bao_cao_khoa_hoc_Hue_CNN_LSTM_v5_final.tex`: file LaTeX chính.
- `report_latex/Bao_cao_khoa_hoc_Hue_CNN_LSTM_v5_final.pdf`: bản PDF đã biên dịch, 17 trang.
- `report_latex/images/`: toàn bộ hình ảnh được gọi trong file LaTeX.
- `source_code/HueWeather_AI.rar`: mã nguồn dự án gốc do người dùng cung cấp.
- `source_code/source_code_manifest.txt`: danh sách file bên trong gói RAR.
- `reference/bai_bao_da_duyet.pdf`: bài báo khoa học đã duyệt dùng để đối chiếu nội dung.

## Cách biên dịch LaTeX

Có thể upload toàn bộ thư mục `report_latex` lên Overleaf, sau đó đặt `Bao_cao_khoa_hoc_Hue_CNN_LSTM_v5_final.tex` làm file chính và compile bằng pdfLaTeX.

Nếu biên dịch cục bộ:

```bash
cd report_latex
pdflatex Bao_cao_khoa_hoc_Hue_CNN_LSTM_v5_final.tex
pdflatex Bao_cao_khoa_hoc_Hue_CNN_LSTM_v5_final.tex
```

## Lưu ý về mã nguồn

File mã nguồn gốc là RAR5. Nếu cần mở trên máy cá nhân, dùng WinRAR, 7-Zip hoặc `unrar`.
