import wikipedia
import os

# Đặt ngôn ngữ tiếng Việt
wikipedia.set_lang("vi")

tech_companies = [
    "OpenAI", "Microsoft", "Google", "Apple Inc.", 
    "Meta Platforms", "Nvidia", "Amazon (công ty)"
]

corpus_data = ""

for company in tech_companies:
    try:
        print(f"Đang tải dữ liệu cho: {company}...")
        # Lấy tóm tắt (summary)
        page_content = wikipedia.summary(company, sentences=10) 
        corpus_data += f"\n--- {company} ---\n" + page_content + "\n"
    except Exception as e:
        print(f"Lỗi khi tải {company}: {e}")

# Lưu vào thư mục data
os.makedirs("data", exist_ok=True)
out_path = os.path.join("data", "tech_company_corpus.txt")

with open(out_path, "w", encoding="utf-8") as file:
    file.write(corpus_data)

print(f"Đã tạo xong file {out_path}!")