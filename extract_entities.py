import os
import json
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Schema định nghĩa cấu trúc Triples
class Triple(BaseModel):
    subject: str = Field(description="Thực thể nguồn (Node), ví dụ: 'OpenAI', 'Microsoft'. Dùng tên gốc ngắn gọn nhất.")
    relation: str = Field(description="Quan hệ giữa Subject và Object. Luôn dùng IN HOA có_gạch_dưới, ví dụ: 'FOUNDED_BY', 'PRODUCES', 'PARTNERS_WITH', 'LOCATED_IN'.")
    object: str = Field(description="Thực thể đích (Node), ví dụ: 'ChatGPT', 'Mỹ'. Dùng tên gốc ngắn gọn nhất.")

class KnowledgeGraph(BaseModel):
    triples: List[Triple] = Field(description="Danh sách các quan hệ (Triples) trích xuất được từ văn bản.")

def extract_information():
    # Khởi tạo LLM với cấu trúc đầu ra ép buộc
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    llm_structured = llm.with_structured_output(KnowledgeGraph)

    # Khởi tạo Prompt Template
    prompt = PromptTemplate.from_template(
        "Bạn là một chuyên gia trích xuất dữ liệu biểu đồ tri thức (Knowledge Graph).\n"
        "Nhiệm vụ của bạn là đọc văn bản sau và trích xuất các thực thể cùng mối quan hệ giữa chúng.\n"
        "Đảm bảo đầu ra hoàn toàn tuân thủ dưới dạng danh sách Triples: [Subject, Relation, Object].\n\n"
        "Văn bản:\n{text}\n\n"
        "Yêu cầu:\n"
        "- Thực thể phải ngắn gọn, chính xác (vd: Tên Công ty, Tên Người, Tên Sản phẩm).\n"
        "- Gom cụm (Deduplication) ngầm định: nếu nhắc đến 'Microsoft' và 'Microsoft Corp.', chỉ dùng 'Microsoft'.\n"
        "- Trích xuất càng nhiều quan hệ có ý nghĩa càng tốt."
    )
    
    chain = prompt | llm_structured

    # Đường dẫn corpus
    input_file = os.path.join("data", "tech_company_corpus.txt")
    if not os.path.exists(input_file):
        print(f"File {input_file} không tồn tại!")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        content = f.read()

    # Tách nhỏ văn bản theo từng công ty để LLM dễ xử lý và không vượt context window
    chunks = content.split("---")
    
    all_triples = []
    
    print("Bắt đầu tiến trình trích xuất Triples...")
    for chunk in chunks:
        text = chunk.strip()
        if not text:
            continue
            
        print(f"Đang xử lý chunk: {text[:30]}...")
        
        try:
            result = chain.invoke({"text": text})
            for t in result.triples:
                all_triples.append({
                    "subject": t.subject,
                    "relation": t.relation,
                    "object": t.object
                })
        except Exception as e:
            print(f"Lỗi khi xử lý đoạn văn bản: {e}")

    # Lưu lại kết quả xuống file JSON
    output_file = os.path.join("data", "extracted_triples.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_triples, f, ensure_ascii=False, indent=4)
    
    print(f"Trích xuất hoàn tất! Tìm thấy tổng cộng {len(all_triples)} relations.")
    print(f"Dữ liệu đã được lưu tại: {output_file}")

if __name__ == "__main__":
    extract_information()