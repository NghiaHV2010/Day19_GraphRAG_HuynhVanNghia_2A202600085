# LAB DAY 19: XÂY DỰNG HỆ THỐNG GRAPHRAG VỚI TECH COMPANY CORPUS

---

## 1. MỤC TIÊU BÀI HỌC

- Hiểu rõ quy trình trích xuất thực thể (**Entity Extraction**) và quan hệ (**Relation Extraction**) từ văn bản thô  
- Làm quen với các thư viện quản lý đồ thị: **NetworkX**, **Neo4j** và framework mã nguồn mở **NodeRAG**  
- Xây dựng hoàn chỉnh một pipeline **GraphRAG**: từ lập chỉ mục (**Indexing**) đến truy vấn đa bước (**Multi-hop Querying**)  
- Đánh giá sự khác biệt về độ chính xác giữa **Flat RAG** và **GraphRAG**

---

## 2. PHẦN 1: NGHIÊN CỨU VÀ CHUẨN BỊ (RESEARCH)

### 2.1. Quy trình xử lý dữ liệu đồ thị

Sinh viên cần trả lời được các câu hỏi:

- **Entity Extraction**:  
  Làm sao để LLM phân biệt được đâu là thực thể (Node) và đâu là thuộc tính?

- **Graph Construction**:  
  Tại sao việc khử trùng lặp (**Deduplication**) lại quan trọng trong đồ thị?

- **Query Answering**:  
  Sự khác biệt giữa duyệt đồ thị theo chiều rộng (**BFS**) và tìm kiếm vector thông thường là gì?

---

### 2.2. Tìm hiểu công cụ

- **NetworkX**  
  Thư viện Python dùng để nghiên cứu các mạng lưới phức tạp.  
  Phù hợp cho việc tạo prototype nhanh.

- **Neo4j**  
  Cơ sở dữ liệu đồ thị chuẩn công nghiệp, sử dụng ngôn ngữ truy vấn **Cypher**.

- **NodeRAG**  
  Framework mã nguồn mở xây dựng trên nền NetworkX, giúp đơn giản hóa việc tích hợp GraphRAG vào ứng dụng Python.

---

## 3. PHẦN 2: ENVIRONMENT SETUP

### Cài đặt thư viện cơ bản

```bash
pip install networkx matplotlib neo4j openai pandas