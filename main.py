import cv2
import os
import numpy as np
import pandas as pd
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance
from flask import Flask, request, jsonify, send_from_directory
from selenium_search import search_google_and_extract_info
from feature_matcher import find_best_match_cosine
from selenium_search import process_image_for_search
from flask_cors import CORS
import mysql.connector

# Cấu hình kết nối MySQL
db_config = {
    'host': '127.0.0.1',
    'user': 'root',
    'password': '',
    'database': 'paint_recogn'
}

# Kết nối đến MySQL
conn = mysql.connector.connect(**db_config)

# Tạo con trỏ để thực hiện các truy vấn
cursor = conn.cursor()

# Truy vấn lấy model_path từ bảng paintings_models
cursor.execute("SELECT txt_name, csv_name, pth_name FROM api_configs LIMIT 1")

# Lấy kết quả truy vấn
config = cursor.fetchone()

if config is not None:
    CLASS_TXT = config[0]
    VAL_CSV = config[1]
    WEIGHT_PATH = config[2]

else:
    print("Không tìm thấy cấu hình trong cơ sở dữ liệu.")

# Đóng con trỏ và kết nối
cursor.close()
conn.close()

# ========== Load Mappings ==========
class_to_artist = {}
with open(CLASS_TXT, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split(" ", 1)
        if len(parts) == 2:
            class_id = int(parts[0])
            artist_name = parts[1].replace("_", " ")
            class_to_artist[class_id] = artist_name

# Đọc file val.csv
val_df = pd.read_csv(VAL_CSV, header=None, names=["filename", "class_id"])

# Tạo mapping filename (chỉ tên file, bỏ path) → class_id
filename_to_class = {
    os.path.basename(filename).strip().lower(): int(class_id)
    for filename, class_id in zip(val_df["filename"], val_df["class_id"])
}

# ========== Load Model ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    resnet = models.resnet50(weights=None)
    resnet.fc = torch.nn.Linear(resnet.fc.in_features, 27)
    state_dict = torch.load(WEIGHT_PATH, map_location=device)
    resnet.load_state_dict(state_dict)
    resnet = resnet.to(device).eval()
    print(f"Đã tải mô hình thành công từ {WEIGHT_PATH}")
except FileNotFoundError:
    raise FileNotFoundError(f"Không tìm thấy file trọng số tại {WEIGHT_PATH}")
except RuntimeError as e:
    raise RuntimeError(f"Lỗi khi tải trọng số: {e}")

# Tạo feature extractor
feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
feature_extractor = feature_extractor.to(device).eval()

# ========== Feature Extraction ==========
def correct_image_orientation(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
    if lines is not None:
        angle = np.mean([line[0][1] for line in lines]) * 180 / np.pi
        if abs(angle - 90) < 45:
            angle -= 90
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h))
        cv2.imwrite(image_path, rotated)
    return image_path

def normalize_color(image):
    img = Image.open(image).convert("RGB")
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(1.0)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.0)
    return img

def extract_feature_vector(image_path):
    try:
        img = normalize_color(image_path)
        image_path = correct_image_orientation(image_path)
        img = Image.open(image_path).convert("RGB")

        transforms_list = [
            transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.RandomRotation(10),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        ]

        features = []
        for t in transforms_list:
            img_tensor = t(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = feature_extractor(img_tensor).view(1, -1)
            features.append(feat.cpu().numpy())

        return np.mean(features, axis=0)
    except Exception as e:
        print(f"Lỗi xử lý ảnh {image_path}: {e}")
        return None

# ========== Parse Info from File Name ==========
def parse_painting_info(file_name):
    """
    Trích xuất thông tin từ tên file dạng: aaron-siskind_acolman-1-1955.jpg
    → photographer: aaron-siskind
    → painting_title: acolman-1-1955
    """
    try:
        filename = os.path.splitext(os.path.basename(file_name))[0]
        if "_" in filename:
            parts = filename.split("_")
            photographer = parts[0]
            painting_title = "_".join(parts[1:])
            return photographer, painting_title
        else:
            return "Không rõ", filename
    except Exception:
        return "Không rõ", "Không rõ"

def get_artist_from_class(file_name):
    file_name = os.path.basename(file_name).strip().lower()
    class_id = filename_to_class.get(file_name, None)
    if class_id is not None:
        return class_to_artist.get(class_id, "Không rõ")
    return "Không rõ"

# ========== Flask API ==========
app = Flask(__name__)
CORS(app)
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return '''
            <h2>Upload ảnh để nhận diện tranh</h2>
            <form method="POST" enctype="multipart/form-data">
                <input type="file" name="image" accept="image/*" required>
                <input type="submit" value="Upload">
            </form>
        '''

    if "image" not in request.files:
        return jsonify({"error": "Không có ảnh được cung cấp"}), 400

    image_file = request.files["image"]

    if image_file.filename == "":
        return jsonify({"error": "Tên file không hợp lệ"}), 400
    temp_image_path = "temp.jpg"
    try:
        # Lưu ảnh tạm thời
        image = Image.open(image_file).convert("RGB")
        image.save(temp_image_path)

        # 1️⃣ Tìm trong dataset trước
        input_vector = extract_feature_vector(temp_image_path)
        best_match = find_best_match_cosine(input_vector)

        if best_match:
            photographer, painting_title = parse_painting_info(best_match["file_name"])
            author = get_artist_from_class(best_match["file_name"])

            info = {
                "painting_title": painting_title,
                "artist": author,
                "style": best_match["style"],
                "photographer": photographer,
                "similarity": float(best_match["similarity"]),
                "matched_file": best_match["file_name"],
                "description": best_match.get("description", "Không có mô tả.")
            }

            return jsonify({"source": "Dataset Cosine", "info": info})

        # 2️⃣ Nếu không có trong dataset → fallback sang Google Search
        google_info = search_google_and_extract_info(temp_image_path)

        if google_info and "error" not in google_info:
            return jsonify(google_info)  # 🔥 Trả về kết quả Google Search nếu có ảnh hợp lệ

        # 3️⃣ Nếu Google Search không có kết quả → Xử lý ảnh đã tải xuống
        process_result = process_image_for_search(temp_image_path)

        if process_result:
            return jsonify(process_result)  # 🔥 Trả về kết quả sau khi xử lý ảnh tải về

        # ❌ Nếu không tìm thấy gì cả → Trả lỗi cuối cùng
        return jsonify({"error": "Không tìm thấy tranh trong dataset, Google Search hoặc xử lý ảnh tải xuống."})


    finally:
        if os.path.exists(temp_image_path):
            os.remove(temp_image_path)


# ========== Run App ==========
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=55020, debug=False)

