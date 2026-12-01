# Hướng dẫn đưa code bài báo lên GitHub (thuthuypht)

## Cách 1: Trên giao diện website GitHub

1. Đăng nhập https://github.com/thuthuypht/.
2. Vào dấu **+** ở góc phải → **New repository** (hoặc mở https://github.com/new).
3. Repository name gợi ý: `evmvf-rumour-stance`. Mô tả: `Reproducible code and event-disjoint evaluation for rumour stance classification`.
4. Chọn **Private** để rà soát trước; sau khi đối chiếu bản thảo và đồng tác giả thì đổi thành **Public**. Nếu muốn tải lên file có sẵn, không cần chọn tạo sẵn README/license/.gitignore.
5. Giải nén file ZIP trên máy tính. **GitHub không tự giải nén các ZIP được upload.**
6. Mở repository mới → **Add file** → **Upload files** (hoặc kéo các file và các thư mục đã giải nén vào trang tải lên). Kiểm tra các thư mục `src`, `notebooks`, `docs`, `scripts`, `results/aggregate` và file `README.md`; hoàn tất bằng **Commit changes**.
7. Kiểm tra repo đã có `src/stage41/stage41_deadline.py`, `README.md` và hình `results/aggregate/FIG_01_SAME_PROTOCOL_MACRO_F1.png`.

Lưu ý: tải lên web có giới hạn kích thước/số file; với nhiều thư mục, dùng Git ở Cách 2 là ổn định nhất.

## Cách 2: Windows PowerShell và Git (khuyến nghị)

Cài Git tại https://git-scm.com/downloads/win nếu chưa có. Trên GitHub tạo repo rỗng `evmvf-rumour-stance` (không tạo sẵn README), giải nén gói mã nguồn và mở PowerShell ngay tại thư mục vừa giải nén:

```powershell
git init
git branch -M main
git add .
git commit -m "Initial research code release for EVMVF manuscript"
git remote add origin https://github.com/thuthuypht/evmvf-rumour-stance.git
git push -u origin main
```

Nếu `git commit` yêu cầu thông tin tác giả, thiết lập `git config --global user.name "Your Name"` và `git config --global user.email "your-email@example.com"` trước khi commit. Khi GitHub yêu cầu xác thực, dùng trình đăng nhập Git Credential Manager; không dán mật khẩu hoặc token trong notebook.

## Kiểm tra sau khi upload

- Trang repo: https://github.com/thuthuypht/evmvf-rumour-stance (chỉ tồn tại sau khi bạn tạo).
- Chọn `Settings` → `General` → `Danger Zone` → `Change repository visibility` nếu đổi từ Private sang Public (tùy quyền truy cập).
- Nếu chuẩn bị công bố chính thức: chọn license được nhóm tác giả đồng ý; tạo GitHub Release/tag và Zenodo DOI (nếu cần) sau khi kết quả và quyền chia sẻ được xác minh.

**Không upload** `data/local`, các file `*_PRIVATE.csv`, `STAGE41_FROZEN_INPUTS.zip`, cache mô hình hay thông tin bí mật.
