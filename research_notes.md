# Phase 2: Research & Conceptual Understanding

Dưới đây là các câu trả lời lý thuyết phục vụ cho quá trình thiết kế hệ thống GraphRAG.

## 1. Entity Extraction: Làm sao để LLM phân biệt được đâu là thực thể (Node) và đâu là thuộc tính?
- **Định nghĩa Schema rõ ràng**: Cung cấp cho LLM một Pydantic Schema dạng JSON cụ thể thông qua Framework (như LangChain Structured Output) trong đó quy định rõ:
  - **Entity (Node)**: Là các danh từ cốt lõi, đối tượng độc lập (Ví dụ: `Company`, `Person`, `Product`, `Technology`).
  - **Attribute (Property)**: Là thông tin mô tả, bổ sung dính kèm với Node (Ví dụ: `founded_year`, `headquarters_location`, `revenue`).
- **Prompt rules & Few-shot Prompting**: Trình bày rõ ràng luật trong prompt (VD: "Luôn trích xuất tên công ty làm Node, tuổi thọ là thuộc tính của Node đó"). Đồng thời, cung cấp 2-3 ví dụ (few-shot examples) biểu diễn văn bản thô chuyển thành cấu trúc Triples + Properties tương ứng để LLM học theo.

## 2. Graph Construction: Tại sao việc khử trùng lặp (Deduplication) lại quan trọng trong đồ thị?
- **Tránh phân mảnh đồ thị (Graph Fragmentation)**: Trong nhiều văn bản khác nhau, cùng một thực thể có thể được viết dưới các biến thể tên gọi khác nhau (Ví dụ: "OpenAI", "Open AI", "Open-AI", "OAI"). Nếu không khử trùng lặp (Entity Resolution), đồ thị sẽ sinh ra nhiều Node rời rạc rải rác đại diện cho cùng một thứ.
- **Bảo toàn khả năng Multi-hop Traversing**: Khử trùng lặp giúp gom cụm tất cả các cạnh (relationships) trỏ về đúng 1 single Node. Nhờ đó, đường đi trong thuật toán duyệt đồ thị không bị kẹt hay đứt gãy, đảm bảo hệ thống lấy ra được tập context đầy đủ và liên kết chuẩn xác nhất.

## 3. Query Answering: Sự khác biệt giữa duyệt đồ thị theo chiều rộng (BFS) và tìm kiếm vector thông thường là gì?
- **Vector Similarity Search (Flat RAG)**: 
  - So khớp dựa trên khoảng cách của text embedding trong không gian đa chiều (Semantic similarity). 
  - Ưu điểm: Nhanh, bao quát được các truy vấn ngữ nghĩa mơ hồ. 
  - Nhược điểm: Rất kém trong suy luận nhiều bước (multi-hop reasoning) vì không có sự liên kết cấu trúc.
- **Duyệt đồ thị chiều rộng - BFS (GraphRAG)**: 
  - Bắt đầu từ một hoặc vài Node mỏ neo (Entity Linking từ câu hỏi), BFS quét mở rộng các Node và Edge lân cận theo từng Step (depth).
  - Ưu điểm: Lần theo được các dấu vết cấu trúc thực tế đã được định nghĩa. Đem lại câu trả lời mang tính logic nhân quả, chính xác cho câu hỏi dạng chuỗi phức tạp (VD: "Sản phẩm A được phát triển bởi một nhân viên của tập đoàn nào trước đây?").
  - Nhược điểm: Phụ thuộc vào chất lượng trích xuất đỉnh/cạnh ban đầu. Thường được sử dụng kết hợp chung với Vector Search (Hybrid RAG) để tận dụng sức mạnh của cả hai.
