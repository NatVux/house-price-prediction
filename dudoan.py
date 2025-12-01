import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import messagebox, ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Đọc dữ liệu
df = pd.read_csv("Data_Set.csv", header=None)
df.columns = ["index", "year_sold", "house_age", "distance_to_center", "num_shops", "latitude", "longitude", "price"]
df = df.drop(columns=["index"])

# Min-Max Scaling
numeric_cols = ["year_sold", "house_age", "distance_to_center", "num_shops", "latitude", "longitude"]
df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].min()) / (df[numeric_cols].max() - df[numeric_cols].min())

# Chia tập train/test
split_index = int(len(df) * 0.8)
X_train, X_test = df[numeric_cols].values[:split_index], df[numeric_cols].values[split_index:]
y_train, y_test = df["price"].values[:split_index].reshape(-1, 1), df["price"].values[split_index:].reshape(-1, 1)

# Khởi tạo trọng số
input_size = X_train.shape[1]
hidden_size1 = 16
hidden_size2 = 8
W1 = np.random.randn(input_size, hidden_size1) * 0.01
b1 = np.zeros((1, hidden_size1))
W2 = np.random.randn(hidden_size1, hidden_size2) * 0.01
b2 = np.zeros((1, hidden_size2))
W3 = np.random.randn(hidden_size2, 1) * 0.01
b3 = np.zeros((1, 1))

# Learning rate & epochs
learning_rate = 0.001
epochs = 7000
loss_history = []

# Các hàm hỗ trợ
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# Huấn luyện mô hình
for epoch in range(epochs):
    # Lan truyền thuận (forward propagation)
    hidden_layer1 = relu(np.dot(X_train, W1) + b1)
    hidden_layer2 = relu(np.dot(hidden_layer1, W2) + b2)
    output_layer = np.dot(hidden_layer2, W3) + b3

    # Tính toán loss
    loss = mse_loss(y_train, output_layer)
    loss_history.append(loss)

    # Lan truyền ngược (backpropagation)
    output_error = output_layer - y_train
    dW3 = np.dot(hidden_layer2.T, output_error) / len(X_train)
    db3 = np.mean(output_error, axis=0, keepdims=True)

    hidden_error2 = np.dot(output_error, W3.T) * relu_derivative(hidden_layer2)
    dW2 = np.dot(hidden_layer1.T, hidden_error2) / len(X_train)
    db2 = np.mean(hidden_error2, axis=0, keepdims=True)

    hidden_error1 = np.dot(hidden_error2, W2.T) * relu_derivative(hidden_layer1)
    dW1 = np.dot(X_train.T, hidden_error1) / len(X_train)
    db1 = np.mean(hidden_error1, axis=0, keepdims=True)

    # Cập nhật trọng số
    W3 -= learning_rate * dW3
    b3 -= learning_rate * db3
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    # In thông tin Epoch và Loss sau mỗi 500 epochs
    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

# Hàm dự đoán giá nhà
def predict_price(input_data):
    input_data = np.array(input_data).reshape(1, -1)
    hidden_layer1 = relu(np.dot(input_data, W1) + b1)
    hidden_layer2 = relu(np.dot(hidden_layer1, W2) + b2)
    output_layer = np.dot(hidden_layer2, W3) + b3
    return output_layer[0][0]

# Hiển thị biểu đồ loss

def show_loss_plot():
    plot_window = tk.Toplevel(root)
    plot_window.title("Biểu đồ Loss")

    fig, ax = plt.subplots()
    ax.plot(loss_history, label="Training Loss")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.set_title("Training Loss Over Epochs")

    canvas = FigureCanvasTkAgg(fig, master=plot_window)
    canvas.draw()
    canvas.get_tk_widget().pack()

# Hiển thị chi tiết dự đoán
def show_details():
    try:
        year_sold = float(entry_year_sold.get())
        house_age = float(entry_house_age.get())
        distance_to_center = float(entry_distance_to_center.get())
        num_shops = float(entry_num_shops.get())
        latitude = float(entry_latitude.get())
        longitude = float(entry_longitude.get())

        input_data = [
            (year_sold - df["year_sold"].min()) / (df["year_sold"].max() - df["year_sold"].min()),
            (house_age - df["house_age"].min()) / (df["house_age"].max() - df["house_age"].min()),
            (distance_to_center - df["distance_to_center"].min()) / (df["distance_to_center"].max() - df["distance_to_center"].min()),
            (num_shops - df["num_shops"].min()) / (df["num_shops"].max() - df["num_shops"].min()),
            (latitude - df["latitude"].min()) / (df["latitude"].max() - df["latitude"].min()),
            (longitude - df["longitude"].min()) / (df["longitude"].max() - df["longitude"].min())
        ]

        predicted_price = predict_price(input_data)

        detail_window = tk.Toplevel(root)
        detail_window.title("Chi tiết dự đoán")

        ttk.Label(detail_window, text=f"Giá nhà dự đoán: {predicted_price:.2f}", font=("Arial", 12)).pack(pady=10)
        ttk.Label(detail_window, text="Thông số đầu vào đã chuẩn hóa:").pack()
        for i, col in enumerate(numeric_cols):
            ttk.Label(detail_window, text=f"{col}: {input_data[i]:.4f}").pack()
    except ValueError:
        messagebox.showerror("Lỗi", "Vui lòng nhập đúng định dạng số!")
    except Exception as e:
        messagebox.showerror("Lỗi", f"Đã xảy ra lỗi: {str(e)}")

# Tạo giao diện người dùng
root = tk.Tk()
root.title("Dự đoán giá nhà")

frame = ttk.Frame(root, padding="10")
frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

# Thêm các thành phần giao diện
ttk.Label(frame, text="DỰ ĐOÁN GIÁ NHÀ", font=("Arial", 16)).grid(row=0, column=0, columnspan=2, pady=10)

ttk.Label(frame, text="Năm bán:").grid(row=1, column=0, sticky=tk.W, pady=5)
entry_year_sold = ttk.Entry(frame)
entry_year_sold.grid(row=1, column=1, pady=5)

ttk.Label(frame, text="Tuổi nhà:").grid(row=2, column=0, sticky=tk.W, pady=5)
entry_house_age = ttk.Entry(frame)
entry_house_age.grid(row=2, column=1, pady=5)

ttk.Label(frame, text="Khoảng cách đến trung tâm:").grid(row=3, column=0, sticky=tk.W, pady=5)
entry_distance_to_center = ttk.Entry(frame)
entry_distance_to_center.grid(row=3, column=1, pady=5)

ttk.Label(frame, text="Số cửa hàng xung quanh:").grid(row=4, column=0, sticky=tk.W, pady=5)
entry_num_shops = ttk.Entry(frame)
entry_num_shops.grid(row=4, column=1, pady=5)

ttk.Label(frame, text="Vĩ độ:").grid(row=5, column=0, sticky=tk.W, pady=5)
entry_latitude = ttk.Entry(frame)
entry_latitude.grid(row=5, column=1, pady=5)

ttk.Label(frame, text="Kinh độ:").grid(row=6, column=0, sticky=tk.W, pady=5)
entry_longitude = ttk.Entry(frame)
entry_longitude.grid(row=6, column=1, pady=5)

ttk.Button(frame, text="Dự đoán", command=show_details).grid(row=7, column=0, pady=10)
ttk.Button(frame, text="Xóa", command=lambda: [entry.delete(0, tk.END) for entry in [entry_year_sold, entry_house_age, entry_distance_to_center, entry_num_shops, entry_latitude, entry_longitude]]).grid(row=7, column=1, pady=10)

ttk.Button(frame, text="Hiển thị biểu đồ Loss", command=show_loss_plot).grid(row=8, column=0, columnspan=2, pady=10)
# Chạy ứng dụng
root.mainloop()