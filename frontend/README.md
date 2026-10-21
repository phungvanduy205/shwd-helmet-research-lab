# Giao diện SHWD

React + TypeScript + Vite. Màn hình Camera là trang mặc định, gọi backend Python qua Vite proxy /api tới 127.0.0.1:8000.

Hướng dẫn đầy đủ về cài đặt, camera, train, evaluate và nạp model: xem ../README.md.

Chạy 
pm run dev trong thư mục này khi backend đã bật. 
pm run build kiểm tra TypeScript và đóng gói. 
ode scripts/check-data.cjs kiểm tra dữ liệu và schema metrics.

Không có trọng số được huấn luyện sẵn. Các khung nhãn ở mục Dữ liệu là ground truth. Kết quả camera chỉ xuất hiện khi đăng ký model SHWD hợp lệ. Metrics nhập tại mục Thực nghiệm là các phép đo từ run, không được tự tạo hoặc suy từ ảnh mẫu.
