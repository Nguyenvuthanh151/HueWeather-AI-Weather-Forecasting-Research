## 📌 Hướng dẫn Thêm Logo Trường

### Bước 1: Copy file logo vào thư mục `assets`

Dùng PowerShell hoặc Command Prompt:

```powershell
Copy-Item -Path "C:\Users\Admin\Downloads\anh-mo-ta.png" -Destination "C:\code.python\storm_ai\assets\"
```

Hoặc Windows Explorer:
1. Mở `C:\Users\Admin\Downloads\`
2. Tìm file `anh-mo-ta.png`
3. Copy → Paste vào `C:\code.python\storm_ai\assets\`

### Bước 2: Kiểm tra cấu trúc thư mục

```
C:\code.python\storm_ai\
├── app.py
├── train_model.py
├── assets/
│   └── anh-mo-ta.png  ← File logo
├── data/
├── model/
└── ...
```

### Bước 3: Chạy ứng dụng

```bash
cd C:\code.python\storm_ai
streamlit run app.py
```

### Kết quả

Logo trường sẽ hiển thị ở **góc trên bên trái** cùng với tiêu đề:
```
[LOGO] | 🌤️ Hệ thống Dự báo Thời tiết AI
        | Khu vực Thành phố Huế
```

### 🔧 Troubleshooting

- **Logo không hiển thị?** → Kiểm tra file tồn tại trong `assets/anh-mo-ta.png`
- **Lỗi khi chạy?** → Đảm bảo file format là `.png`
- **Logo quá lớn?** → Sửa `width=120` (dòng 246) thành giá trị nhỏ hơn (ví dụ: 100)
