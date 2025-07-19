import base64
import os
import time
import uuid
import json
import re
import requests
from bs4 import BeautifulSoup
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import undetected_chromedriver as uc
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize
from selenium.webdriver.common.action_chains import ActionChains
from extract_dino_features import extract_dino_features
from detect_image import crop_painting
import google.generativeai as genai
import openai
import mysql.connector

# Cấu hình kết nối MySQL
db_config = {
    'host': '127.0.0.1',
    'user': 'root',
    'password': '',
    'database': 'paint_recogn'
}

# Khởi tạo biến API key
google_key = None
gpt_key = None

# Kết nối đến MySQL
try:
    conn = mysql.connector.connect(**db_config)
    cursor = conn.cursor()

    # Truy vấn lấy thông tin cấu hình từ bảng api_configs
    cursor.execute("SELECT api_key, llm_name FROM api_configs WHERE llm_name IN ('Gemini', 'ChatGPT')")

    # Lấy tất cả kết quả truy vấn
    configs = cursor.fetchall()

    # Cấu hình API
    for config in configs:
        api_key = config[0]      # api_key từ cơ sở dữ liệu
        llm_name = config[1]     # llm_name từ cơ sở dữ liệu

        print(f"LLM Name: {llm_name}")
        print(f"API Key: {api_key}")

        # Gán giá trị vào biến tương ứng
        if llm_name == 'Gemini':
            google_key = api_key
        elif llm_name == 'ChatGPT':
            gpt_key = api_key

    # Kiểm tra nếu không tìm thấy cấu hình
    if not configs:
        print("Lỗi: Không tìm thấy cấu hình trong cơ sở dữ liệu.")
        raise ValueError("Không tìm thấy API key trong cơ sở dữ liệu.")

except mysql.connector.Error as err:
    print(f"Lỗi kết nối hoặc truy vấn cơ sở dữ liệu: {err}")
    raise ValueError(f"Không thể kết nối cơ sở dữ liệu: {err}")
finally:
    # Đảm bảo đóng cursor và kết nối trong mọi trường hợp
    if 'cursor' in locals() and cursor is not None:
        try:
            cursor.close()
            print("Đã đóng cursor.")
        except mysql.connector.Error as err:
            print(f"Lỗi khi đóng cursor: {err}")
    if 'conn' in locals() and conn.is_connected():
        try:
            conn.close()
            print("Đã đóng kết nối cơ sở dữ liệu.")
        except mysql.connector.Error as err:
            print(f"Lỗi khi đóng kết nối: {err}")

# Kiểm tra và gán API key
if not google_key:
    print("Lỗi: Không tìm thấy API key cho Gemini trong cơ sở dữ liệu.")
    raise ValueError("API key cho Gemini không được tìm thấy.")
if not gpt_key:
    print("Lỗi: Không tìm thấy API key cho ChatGPT trong cơ sở dữ liệu.")
    raise ValueError("API key cho ChatGPT không được tìm thấy.")

GOOGLE_API_KEY = google_key
OPENAI_API_KEY = gpt_key

# Cấu hình API Google Gemini và OpenAI
try:
    genai.configure(api_key=GOOGLE_API_KEY)
    print("Đã cấu hình API Google Gemini thành công.")
except Exception as e:
    print(f"Lỗi cấu hình API Google Gemini: {e}")
    raise ValueError(f"Không thể cấu hình API Google Gemini: {e}")

try:
    openai.api_key = OPENAI_API_KEY
    print("Đã cấu hình API OpenAI thành công.")
except Exception as e:
    print(f"Lỗi cấu hình API OpenAI: {e}")
    raise ValueError(f"Không thể cấu hình API OpenAI: {e}")

SIM_THRESHOLD = 0.55
output_image = "D:/LuanVanTotNghiep/NhanDienThongTinTranh/demo.jpg"
EXCLUDED_DOMAINS = [
    "google.com", "accounts.google.com", "policies.google.com", "support.google.com",
    "myactivity.google.com", "www.google.com.vn", "www.google.com"
]

def is_valid_article_url(img_url):
    if not img_url:
        return False
    if img_url.startswith("data:image"):
        return False
    if "logo" in img_url.lower() or "icon" in img_url.lower():
        return False
    return True

def save_temp_image(image):
    save_dir = "D:/LuanVanTotNghiep/NhanDienThongTinTranh/"
    os.makedirs(save_dir, exist_ok=True)
    filename = f"temp_{uuid.uuid4().hex}.jpg"
    temp_file_path = os.path.join(save_dir, filename)
    cv2.imwrite(temp_file_path, image)
    return temp_file_path

def preprocess_image(image, mode='gray'):
    if mode == 'gray':
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif mode == 'rgb' and len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif mode == 'hsv':
        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return image

def histogram_matching(image1, image2):
    similarity_hsv = 0
    if len(image1.shape) == 3:
        image1_hsv = cv2.cvtColor(image1, cv2.COLOR_BGR2HSV)
        image2_hsv = cv2.cvtColor(image2, cv2.COLOR_BGR2HSV)
    else:
        raise ValueError("Ảnh đầu vào phải có 3 kênh màu BGR!")
    for i in range(3):
        hist1 = cv2.calcHist([image1_hsv], [i], None, [256], [0, 256])
        hist2 = cv2.calcHist([image2_hsv], [i], None, [256], [0, 256])
        hist1 = cv2.normalize(hist1, hist1).flatten()
        hist2 = cv2.normalize(hist2, hist2).flatten()
        similarity_hsv += cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    similarity_hsv /= 3
    image1_gray = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    image2_gray = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    hist1_gray = cv2.calcHist([image1_gray], [0], None, [256], [0, 256])
    hist2_gray = cv2.calcHist([image2_gray], [0], None, [256], [0, 256])
    hist1_gray = cv2.normalize(hist1_gray, hist1_gray).flatten()
    hist2_gray = cv2.normalize(hist2_gray, hist2_gray).flatten()
    similarity_gray = cv2.compareHist(hist1_gray, hist2_gray, cv2.HISTCMP_CORREL)
    alpha = 0.7
    beta = 0.3
    total_similarity = alpha * similarity_hsv + beta * similarity_gray
    return total_similarity

def ssim_compare(image1, image2):
    image2_resized = resize(image2, image1.shape, anti_aliasing=True)
    min_dim = min(image1.shape[0], image1.shape[1])
    win_size = min(7, min_dim)
    image1 = image1.astype(np.float64)
    image2_resized = image2_resized.astype(np.float64)
    data_range = image1.max() - image1.min()
    return ssim(image1, image2_resized, channel_axis=-1, win_size=win_size, data_range=data_range)

def sift_match(image1, image2):
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(image1, None)
    kp2, des2 = sift.detectAndCompute(image2, None)
    if des1 is None or des2 is None:
        return 0
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]
    return len(good_matches) / min(len(kp1), len(kp2))

def dino_similarity(image1, image2):
    features1 = extract_dino_features(image1)
    features2 = extract_dino_features(image2)
    if features1 is None or features2 is None:
        print("❌ DINO không trích xuất được đặc trưng.")
        return 0
    cosine_sim = np.dot(features1, features2) / (np.linalg.norm(features1) * np.linalg.norm(features2))
    print(f"🧠 DINO Cosine Similarity: {cosine_sim}")
    return cosine_sim

def process_image_for_search(image_path):
    temp_image_path = None
    try:
        crop_painting(image_path, output_image)
        image = cv2.imread(output_image)
        image_rgb = preprocess_image(image, mode='rgb')
        image_gray = preprocess_image(image, mode='gray')
        image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        print(f"Image loaded: {image.shape}")
        best_image = None
        images_to_process = "D:/LuanVanTotNghiep/NhanDienThongTinTranh/temp_images"
        image_files = [os.path.join(images_to_process, f) for f in os.listdir(images_to_process)]
        images = []
        for img_path in image_files:
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
            else:
                print(f"❌ Không thể đọc ảnh: {img_path}")

        if not images:
            print("Không có ảnh nào để so sánh.")
            return None
        for img in images:
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            dino_score = dino_similarity(image, img)
            if dino_score > SIM_THRESHOLD:
                best_image = img
                break
        if best_image is None:
            extracted_info = {
                "source": "Google Image",
                "Agent Debate": {
                    "information": {
                        "title": "Không có thông tin",
                        "artist": "Không có thông tin",
                        "style": "Không có thông tin",
                        "genre": "Không có thông tin",
                        "year": "Không có thông tin",
                        "description": "Không có thông tin",
                        "artistic_features": "Không có thông tin",
                        "additional_info": "Không có thông tin"
                    }
                }
            }
            return extracted_info
        temp_image_path = save_temp_image(best_image)
        print(temp_image_path)
        result = search_google_and_extract_info(temp_image_path)
        return result
    finally:
        if temp_image_path and os.path.exists(temp_image_path):
            os.remove(temp_image_path)
            print(f"Đã xóa file: {temp_image_path}")
        else:
            print(f"File {temp_image_path} không tồn tại hoặc chưa được tạo.")

def extract_info_from_article(page_url):
    try:
        response = requests.get(page_url, timeout=10)
        if response.status_code != 200:
            return {"description": "Không rõ", "source_page": page_url}
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = soup.find_all("p")
        description = " ".join([p.text.strip() for p in paragraphs]) if paragraphs else "Không rõ"
        return {"description": description, "source_page": page_url}
    except Exception as e:
        return {"description": f"Lỗi phân tích bài báo: {e}", "source_page": page_url}

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def clean_text(text):
    """Chuyển đổi dữ liệu dạng key: value hoặc danh sách thành chuỗi văn bản thuần."""
    if not text:
        return "Không có thông tin"
    if isinstance(text, list):
        return ", ".join(str(item) for item in text)
    if isinstance(text, str):
        cleaned = re.sub(r'(\w+)\s*:\s*([^\n,]+)', r'\1 - \2', text)
        return cleaned.strip()
    return str(text)

def extract_info_from_gemini(image_path, articles, model_name="gemini-2.0-flash"):
    try:
        description_text = " ".join([article["description"] for article in articles])
        image_data = encode_image(image_path)
        prompt = (
            f"Phân tích bức tranh từ hình ảnh và thông tin bài viết dưới đây: {description_text}. "
            "Trả về kết quả dưới dạng JSON với cấu trúc sau:\n"
            "{\n"
            "  \"title\": \"<Tên bức tranh>\",\n"
            "  \"artist\": \"<Tên nghệ sĩ>\",\n"
            "  \"style\": \"<Phong cách nghệ thuật>\",\n"
            "  \"genre\": \"<Thể loại>\",\n"
            "  \"year\": \"<Năm sáng tác>\",\n"
            "  \"description\": \"<Mô tả chi tiết>\",\n"
            "  \"artistic_features\": \"<Đặc điểm nghệ thuật nổi bật>\",\n"
            "  \"additional_info\": \"<Thông tin bổ sung>\"\n"
            "}\n"
            "Đảm bảo tất cả các trường đều là chuỗi văn bản tiếng Việt, không sử dụng định dạng key:value hoặc danh sách."
        )
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(
            contents=[{"mime_type": "image/jpeg", "data": image_data}, prompt]
        )
        result = response.text if hasattr(response, 'text') else response.content if hasattr(response, 'content') else ""
        print(f"Result from {model_name}:", result)
        if not result:
            return {"error": f"Không có kết quả trả về từ {model_name}."}
        predefined_keywords = {
            "title": ["title", "painting_title", "name_of_painting", "tên_bức_tranh"],
            "artist": ["artist", "name", "author", "tên_nghệ_sĩ", "nghệ_sĩ"],
            "style": ["style", "artistic_style", "genre_style", "phong_cách", "phong_cách_nghệ_thuật"],
            "genre": ["genre", "type", "category", "thể_loại"],
            "year": ["year", "year_of_creation", "creation_year", "năm_sáng_tác"],
            "description": ["description", "details", "painting_description", "mô_tả", "mô_tả_chi_tiết"],
            "artistic_features": ["artistic_features", "special_features", "painting_features", "characteristics",
                                  "đặc_điểm_nghệ_thuật", "thông_tin_bổ_sung"],
            "additional_info": ["additional_information", "extra_info", "additional_details",
                                "additional_info", "yếu_tố_đặc_biệt", "thông_tin_bổ_sung"]
        }
        try:
            result_json = json.loads(result)
            extracted_info = {}
            for key, possible_keys in predefined_keywords.items():
                for possible_key in possible_keys:
                    if possible_key in result_json:
                        extracted_info[key] = clean_text(result_json[possible_key])
                        break
                if key not in extracted_info:
                    extracted_info[key] = "Không có thông tin"
            return extracted_info
        except json.JSONDecodeError:
            extracted_info = {
                "title": "Không có thông tin",
                "artist": "Không có thông tin",
                "style": "Không có thông tin",
                "genre": "Không có thông tin",
                "year": "Không có thông tin",
                "description": "Không có thông tin",
                "artistic_features": "Không có thông tin",
                "additional_info": "Không có thông tin"
            }
            for key, possible_keys in predefined_keywords.items():
                for possible_key in possible_keys:
                    pattern = fr'"{possible_key}"\s*:\s*"([^"]+)"|(?:{possible_key}\s*:\s*([^\n,]+))'
                    match = re.search(pattern, result)
                    if match:
                        extracted_info[key] = clean_text(match.group(1) or match.group(2))
                        break
            return extracted_info
    except Exception as e:
        return {"error": f"Lỗi khi trích xuất thông tin từ {model_name}: {str(e)}"}

def extract_info_from_chatgpt(image_path, articles, model_name="gpt-4o-mini"):
    try:
        description_text = " ".join([article["description"] for article in articles])
        image_data = encode_image(image_path)
        prompt = (
            f"Phân tích bức tranh từ hình ảnh và thông tin bài viết dưới đây: {description_text}. "
            "Trả về kết quả dưới dạng JSON với cấu trúc sau:\n"
            "{\n"
            "  \"title\": \"<Tên bức tranh>\",\n"
            "  \"artist\": \"<Tên nghệ sĩ>\",\n"
            "  \"style\": \"<Phong cách nghệ thuật>\",\n"
            "  \"genre\": \"<Thể loại>\",\n"
            "  \"year\": \"<Năm sáng tác>\",\n"
            "  \"description\": \"<Mô tả chi tiết>\",\n"
            "  \"artistic_features\": \"<Đặc điểm nghệ thuật nổi bật>\",\n"
            "  \"additional_info\": \"<Thông tin bổ sung>\"\n"
            "}\n"
            "Đảm bảo tất cả các trường đều là chuỗi văn bản tiếng Việt, không sử dụng định dạng key:value hoặc danh sách."
        )
        response = openai.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": prompt},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}]}
            ]
        )
        result = response.choices[0].message.content
        print(f"Result from {model_name}:", result)
        if not result:
            return {"error": f"Không có kết quả trả về từ {model_name}."}
        predefined_keywords = {
            "title": ["title", "painting_title", "name_of_painting", "tên_bức_tranh"],
            "artist": ["artist", "name", "author", "tên_nghệ_sĩ", "nghệ_sĩ"],
            "style": ["style", "artistic_style", "genre_style", "phong_cách", "phong_cách_nghệ_thuật"],
            "genre": ["genre", "type", "category", "thể_loại"],
            "year": ["year", "year_of_creation", "creation_year", "năm_sáng_tác"],
            "description": ["description", "details", "painting_description", "mô_tả", "mô_tả_chi_tiết"],
            "artistic_features": ["artistic_features", "special_features", "painting_features", "characteristics",
                                  "đặc_điểm_nghệ_thuật", "thông_tin_bổ_sung"],
            "additional_info": ["additional_information", "extra_info", "additional_details",
                                "additional_info", "yếu_tố_đặc_biệt", "thông_tin_bổ_sung"]
        }
        try:
            result_json = json.loads(result)
            extracted_info = {}
            for key, possible_keys in predefined_keywords.items():
                for possible_key in possible_keys:
                    if possible_key in result_json:
                        extracted_info[key] = clean_text(result_json[possible_key])
                        break
                if key not in extracted_info:
                    extracted_info[key] = "Không có thông tin"
            return extracted_info
        except json.JSONDecodeError:
            extracted_info = {
                "title": "Không có thông tin",
                "artist": "Không có thông tin",
                "style": "Không có thông tin",
                "genre": "Không có thông tin",
                "year": "Không có thông tin",
                "description": "Không có thông tin",
                "artistic_features": "Không có thông tin",
                "additional_info": "Không có thông tin"
            }
            for key, possible_keys in predefined_keywords.items():
                for possible_key in possible_keys:
                    pattern = fr'"{possible_key}"\s*:\s*"([^"]+)"|(?:{possible_key}\s*:\s*([^\n,]+))'
                    match = re.search(pattern, result)
                    if match:
                        extracted_info[key] = clean_text(match.group(1) or match.group(2))
                        break
            return extracted_info
    except Exception as e:
        return {"error": f"Lỗi khi trích xuất thông tin từ {model_name}: {str(e)}"}

def debate_results(gemini_result, chatgpt_result, image_path, articles):
    description_text = " ".join([article["description"] for article in articles])
    debate_prompt = (
        f"Dưới đây là kết quả phân tích bức tranh từ hai mô hình AI:\n"
        f"1. Gemini: {json.dumps(gemini_result, ensure_ascii=False)}\n"
        f"2. ChatGPT: {json.dumps(chatgpt_result, ensure_ascii=False)}\n"
        f"Thông tin bài viết: {description_text}\n"
        "Hãy phân tích sự khác biệt giữa hai kết quả, lập luận để bảo vệ kết quả của bạn và phản bác kết quả của đối thủ. "
        "Tập trung vào:\n"
        "- Tính chính xác: Kết quả có phù hợp với thông tin bài viết và hình ảnh không?\n"
        "- Tính đầy đủ: Kết quả có cung cấp thông tin chi tiết và đầy đủ cho tất cả các trường không?\n"
        "- Tính nhất quán: Kết quả có mâu thuẫn nội tại hoặc với thông tin bài viết không?\n"
        "Trả về lập luận của bạn dưới dạng văn bản tiếng Việt."
    )
    gemini_debate = genai.GenerativeModel("gemini-2.0-flash").generate_content([debate_prompt]).text
    print("Gemini Debate:", gemini_debate)
    chatgpt_debate = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": debate_prompt}]
    ).choices[0].message.content
    print("ChatGPT Debate:", chatgpt_debate)
    return gemini_debate, chatgpt_debate

def arbitrate_results(gemini_result, chatgpt_result, gemini_debate, chatgpt_debate, image_path, articles):
    description_text = " ".join([article["description"] for article in articles])
    arbitration_prompt = (
        f"Dưới đây là kết quả phân tích bức tranh từ hai mô hình AI và lập luận của chúng:\n"
        f"1. Gemini Result: {json.dumps(gemini_result, ensure_ascii=False)}\n"
        f"   Gemini Debate: {gemini_debate}\n"
        f"2. ChatGPT Result: {json.dumps(chatgpt_result, ensure_ascii=False)}\n"
        f"   ChatGPT Debate: {chatgpt_debate}\n"
        f"Thông tin bài viết: {description_text}\n"
        "Hãy đánh giá kết quả và lập luận của cả hai agent dựa trên:\n"
        "- Chất lượng lập luận: Lập luận có logic, rõ ràng và có dẫn chứng cụ thể không?\n"
        "- Tính chính xác: Kết quả có phù hợp với thông tin bài viết không?\n"
        "- Tính đầy đủ: Kết quả có cung cấp thông tin chi tiết và đầy đủ không?\n"
        "- Tính nhất quán: Kết quả có mâu thuẫn nội tại hoặc với thông tin bài viết không?\n"
        "Chọn kết quả tối ưu hoặc kết hợp các phần tốt nhất từ cả hai kết quả. Trả về kết quả cuối cùng dưới dạng JSON với cấu trúc sau:\n"
        "{\n"
        "  \"title\": \"<Tên bức tranh>\",\n"
        "  \"artist\": \"<Tên nghệ sĩ>\",\n"
        "  \"style\": \"<Phong cách>\",\n"
        "  \"genre\": \"<Thể loại>\",\n"
        "  \"year\": \"<Năm sáng tác>\",\n"
        "  \"description\": \"<Mô tả chi tiết>\",\n"
        "  \"artistic_features\": \"<Đặc điểm nghệ thuật nổi bật>\",\n"
        "  \"additional_info\": \"<Thông tin bổ sung>\",\n"
        "  \"arbitration_reason\": \"<Lý do chọn hoặc kết hợp kết quả>\"\n"
        "}\n"
        "Đảm bảo các trường là chuỗi văn bản tiếng Việt, không sử dụng định dạng danh sách hoặc key:value trong nội dung. "
        "Trả về CHỈ JSON thuần, không bao gồm bất kỳ văn bản ngoài như Markdown (```json), chú thích, hoặc định dạng khác."
    )
    try:
        response = openai.chat.completions.create(
            model="gpt-4o",  # Sử dụng GPT-4o làm trọng tài
            messages=[
                {"role": "user", "content": arbitration_prompt}
            ],
        )
        arbitration_result = response.choices[0].message.content
        print("Arbitration Result from GPT-4o:", arbitration_result)
        if not arbitration_result:
            return {
                "error": "Phản hồi từ GPT-4o rỗng",
                "raw_result": arbitration_result
            }
        # Phân tích JSON
        try:
            result_json = json.loads(arbitration_result)
            return result_json
        except json.JSONDecodeError as json_err:
            return {
                "error": f"Không thể phân tích kết quả từ GPT-4o: {str(json_err)}",
                "raw_result": arbitration_result
            }
    except openai.OpenAIError as openai_err:
        return {
            "error": f"Lỗi khi gọi API OpenAI: {str(openai_err)}",
            "raw_result": ""
        }
    except Exception as e:
        return {
            "error": f"Lỗi không xác định: {str(e)}",
            "raw_result": ""
        }

def extract_info_with_debate(image_path, articles):
    try:
        gemini_result = extract_info_from_gemini(image_path, articles)
        chatgpt_result = extract_info_from_chatgpt(image_path, articles)
        if "error" in gemini_result or "error" in chatgpt_result:
            return {"error": "Lỗi trong quá trình phân tích", "gemini": gemini_result, "chatgpt": chatgpt_result}
        gemini_debate, chatgpt_debate = debate_results(gemini_result, chatgpt_result, image_path, articles)
        final_result = arbitrate_results(gemini_result, chatgpt_result, gemini_debate, chatgpt_debate, image_path, articles)
        return {
            "final_result": final_result,
            "gemini_debate": gemini_debate,
            "chatgpt_debate": chatgpt_debate
        }
    except Exception as e:
        return {"error": f"Lỗi trong quá trình tranh luận: {str(e)}"}

def search_google_and_extract_info(image_path):
    print("🔍 Đang tìm kiếm bài báo từ Google Image...")
    chrome_options = uc.ChromeOptions()
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-popup-blocking")
    chrome_options.add_argument("--disable-notifications")
    chrome_options.add_argument("--disable-infobars")
    chrome_options.add_argument("--disable-backgrounding-occluded-windows")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36")
    driver = uc.Chrome(options=chrome_options)
    driver.execute_script("""
        Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
        Object.defineProperty(navigator, 'languages', {get: () => ['en-US', 'en']});
        Object.defineProperty(navigator, 'platform', {get: () => 'Win32'});""")
    try:
        driver.get("https://www.google.com/?hl=vi")
        driver.minimize_window()
        time.sleep(2)
        camera_button = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.XPATH, '//div[@aria-label="Tìm kiếm bằng hình ảnh"]'))
        )
        camera_button.click()
        time.sleep(1)
        file_input = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.XPATH, '//input[@type="file"]'))
        )
        abs_path = os.path.abspath(image_path)
        file_input.send_keys(abs_path)
        time.sleep(5)
        try:
            about_tab = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.XPATH, '//div[contains(text(), "Kết quả khớp chính xác")]')))
            about_tab.click()
            time.sleep(1)
            article_links = driver.find_elements(By.XPATH, '//div[@id="search"]//a[contains(@href, "http")]')
            matched_articles = []
            for link in article_links:
                url = link.get_attribute("href")
                if not url or not is_valid_article_url(url):
                    continue
                article_info = extract_info_from_article(url)
                matched_articles.append(article_info)
                if len(matched_articles) >= 5:
                    break
            gemini_info = extract_info_with_debate(image_path, matched_articles) if matched_articles else {}
            if matched_articles:
                result = {
                    "source": "Google Image",
                    "Agent Debate": {
                        "final_result": gemini_info["final_result"],
                        "gemini_debate": gemini_info["gemini_debate"],
                        "chatgpt_debate": gemini_info["chatgpt_debate"]
                    }
                }
                driver.quit()
                return result
        except Exception as e:
            print(f"❌ Lỗi: {e}")
        try:
            img_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.XPATH, '//div[contains(text(), "Hình ảnh trùng khớp")]')))
            img_tab.click()
            time.sleep(2)
            images = driver.find_elements(By.XPATH, '//div[contains(@class, "gdOPf")]//img')
            if not images:
                print("❌ Không tìm thấy ảnh nào.")
                driver.quit()
                return {"error": "Không tìm thấy ảnh phù hợp."}
            images_to_download = images[:10]
            os.makedirs("temp_images", exist_ok=True)
            action = ActionChains(driver)
            for idx, img in enumerate(images_to_download):
                try:
                    action.move_to_element(img).click().perform()
                    time.sleep(2)
                    large_images = driver.find_elements(By.XPATH, '//div[contains(@class, "p7sI2 PUxBg")]//img')
                    img_url = next((img.get_attribute("src") for img in large_images if img.get_attribute("src")), None)
                    if img_url:
                        with open(f"temp_images/image_{idx + 1}.jpg", "wb") as f:
                            f.write(requests.get(img_url).content)
                        print(f"✅ Đã tải ảnh {idx + 1}: {img_url}")
                except Exception as e:
                    print(f"⚠️ Lỗi khi tải ảnh {idx + 1}: {e}")
            driver.quit()
        except Exception as e:
            print(f"❌ Lỗi khi chuyển tab hình ảnh trùng khớp: {e}")
            driver.quit()
            return {"error": "Không thể chuyển tab hình ảnh trùng khớp."}
    except Exception as ex:
        driver.quit()
        return {"error": f"Lỗi khi tìm kiếm: {ex}"}