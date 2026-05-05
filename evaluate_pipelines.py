import os
import time
import json
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_community.callbacks.manager import get_openai_callback

from query_graph import GraphRAGQueryEngine

load_dotenv()

# ==================================================
# 1. THIẾT LẬP FLAT RAG BẰNG VECTOR STORE
# ==================================================
def setup_flat_rag():
    print("Đang khởi tạo Vector Store (Flat RAG)...")
    with open(os.path.join("data", "tech_company_corpus.txt"), "r", encoding="utf-8") as f:
        text = f.read()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.create_documents([text])
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store

def query_flat_rag(vector_store, query: str):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    docs = vector_store.similarity_search(query, k=3)
    context = "\n".join([d.page_content for d in docs])
    
    prompt = PromptTemplate.from_template(
        "Bạn là trợ lý AI. Trả lời câu hỏi sau dựa trên ngữ cảnh được cung cấp.\n"
        "Ngữ cảnh:\n{context}\n\n"
        "Câu hỏi: {query}\n"
        "Trả lời:"
    )
    chain = prompt | llm
    result = chain.invoke({"context": context, "query": query})
    return result.content, context

# ==================================================
# 2. ĐÁNH GIÁ (LLM AS A JUDGE)
# ==================================================
def llm_judge_evaluate(query: str, answer: str, expected_complexity: str):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = PromptTemplate.from_template(
        "Bạn là giám khảo đánh giá hệ thống Q&A.\n"
        "Câu hỏi đòi hỏi: {expected_complexity}\n"
        "Câu hỏi: {query}\n"
        "Câu trả lời của hệ thống: {answer}\n\n"
        "Chỉ dựa vào câu trả lời trên, hãy cho điểm từ 1 đến 10 về mức độ chính xác và đầy đủ. Chỉ trả về một con số nguyên duy nhất (ví dụ: 8)."
    )
    chain = prompt | llm
    try:
        score = int(chain.invoke({"query": query, "answer": answer, "expected_complexity": expected_complexity}).content.strip())
    except:
        score = 5
    return score

# ==================================================
# 3. 20 CÂU HỎI BENCHMARK
# ==================================================
BENCHMARK_QUESTIONS = [
    "Sản phẩm ChatGPT được tạo ra bởi OpenAI, vậy ai là những người sáng lập tập đoàn này?",
    "Microsoft có những đối thủ cạnh tranh nào trong mảng trí tuệ nhân tạo?",
    "Công ty tạo ra Google Search hiện tại trực thuộc tập đoàn mẹ nào và ai là người dẫn dắt?",
    "Thung lũng Silicon là trụ sở chính của những gã khổng lồ công nghệ nào được đề cập?",
    "Nvidia có vai trò định hình sức mạnh tính toán cho các sản phẩm AI của Meta như thế nào?",
    "Apple Store là dịch vụ của ai và người thiết lập công ty đó là nhân vật tỷ phú nào?",
    "Sự hợp tác giữa OpenAI và Microsoft đem lại lợi ích phần mềm gì?",
    "Người sáng lập của Meta Platforms có liên quan đến các mạng xã hội nào?",
    "Amazon đã thay đổi xu hướng thương mại điện tử và điện toán đám mây với dịch vụ nào?",
    "Các sản phẩm phần cứng nào đóng vai trò cốt lõi trong hệ sinh thái của Apple?",
    "Cha đẻ của hệ điều hành Windows là ai và họ đã thành lập thêm quỹ nào không?",
    "Kể tên những công  ty công nghệ từng đổi tên và tên cũ/mới của họ là gì?",
    "GPU của Nvidia phục vụ cho ngành công nghiệp nào ngoài đồ họa game?",
    "Larry Page và Sergey Brin là những người đứng sau hệ sinh thái nào?",
    "iPhone và iPad là sản phẩm mũi nhọn của công ty nào, và doanh thu đến từ thị trường nào lớn nhất?",
    "Những tập đoàn nào đầu tư hoặc mua lại nhiều công ty công nghệ AI khác?",
    "Sức ảnh hưởng của dòng chip Hopper từ Nvidia đến thị trường AI thế giới?",
    "Dịch vụ lưu trữ và phân phối nội dung của Amazon tên là gì?",
    "Việc Meta định hướng sang Metaverse thể hiện chiến lược thay đổi tập trung vào trải nghiệm nào?",
    "Công nghệ nào đằng sau các ứng dụng trí tuệ nhân tạo sinh tạo của OpenAI?"
]

def run_evaluation():
    print("🔥 Bắt đầu Evaluation - Khởi chạy Baseline Flat RAG & GraphRAG...")
    flat_vs = setup_flat_rag()
    graph_engine = GraphRAGQueryEngine()
    
    results = []
    
    # Tổng kết metrics
    metrics = {
        "flat": {"time": 0.0, "tokens": 0, "cost": 0.0, "score": 0},
        "graph": {"time": 0.0, "tokens": 0, "cost": 0.0, "score": 0}
    }
    
    print("\nChạy Benchmark trên tổng cộng 20 câu hỏi...")
    for i, query in enumerate(BENCHMARK_QUESTIONS):
        print(f"\n--- Câu {i+1}: {query} ---")
        
        # --- TEST FLAT RAG ---
        with get_openai_callback() as cb_flat:
            start = time.time()
            flat_ans, flat_ctx = query_flat_rag(flat_vs, query)
            flat_time = time.time() - start
            flat_tokens = cb_flat.total_tokens
            flat_cost = cb_flat.total_cost
            
        flat_score = llm_judge_evaluate(query, flat_ans, "Suy luận logic và tìm kiếm thông tin đa bước")
        
        # --- TEST GRAPHRAG ---
        with get_openai_callback() as cb_graph:
            start = time.time()
            # 3 steps pipeline
            anchor_entities = graph_engine.extract_entities_from_query(query)
            subgraph = graph_engine.retrieve_subgraph(anchor_entities, depth=2)
            if subgraph:
                graph_ctx = graph_engine.textualize_subgraph(subgraph)
            else:
                graph_ctx = "Không tìm thấy đồ thị."
            graph_ans = graph_engine.synthesize_answer(query, graph_ctx)
            graph_time = time.time() - start
            graph_tokens = cb_graph.total_tokens
            graph_cost = cb_graph.total_cost
            
        graph_score = llm_judge_evaluate(query, graph_ans, "Suy luận logic và tìm kiếm thông tin đa bước trên đồ thị")
        
        # Cập nhật kết quả
        metrics["flat"]["time"] += flat_time
        metrics["flat"]["tokens"] += flat_tokens
        metrics["flat"]["cost"] += flat_cost
        metrics["flat"]["score"] += flat_score
        
        metrics["graph"]["time"] += graph_time
        metrics["graph"]["tokens"] += graph_tokens
        metrics["graph"]["cost"] += graph_cost
        metrics["graph"]["score"] += graph_score
        
        print(f"📉 Flat RAG | Điểm: {flat_score}/10 | Latency: {flat_time:.2f}s | Tokens: {flat_tokens}")
        print(f"📈 GraphRAG | Điểm: {graph_score}/10 | Latency: {graph_time:.2f}s | Tokens: {graph_tokens}")
        
    graph_engine.close()
    
    # Tính trung bình điểm 
    metrics["flat"]["avg_score"] = float(metrics["flat"]["score"]) / len(BENCHMARK_QUESTIONS)
    metrics["graph"]["avg_score"] = float(metrics["graph"]["score"]) / len(BENCHMARK_QUESTIONS)
    
    # Lưu báo cáo
    with open(os.path.join("data", "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
        
    print("\n================ TỔNG KẾT ĐÁNH GIÁ (20 CÂU HỎI) ================")
    print(f"[ FLAT RAG ]")
    print(f"- Độ chính xác (LLM Judge): {metrics['flat']['avg_score']}/10")
    print(f"- Tổng thời gian (Latency): {metrics['flat']['time']:.2f}s")
    print(f"- Tổng Token sử dụng:       {metrics['flat']['tokens']} tokens")
    print(f"- Chi phí ước tính (Cost):  ${metrics['flat']['cost']:.4f}")
    
    print(f"\n[ GRAPHRAG ]")
    print(f"- Độ chính xác (LLM Judge): {metrics['graph']['avg_score']}/10")
    print(f"- Tổng thời gian (Latency): {metrics['graph']['time']:.2f}s")
    print(f"- Tổng Token sử dụng:       {metrics['graph']['tokens']} tokens")
    print(f"- Chi phí ước tính (Cost):  ${metrics['graph']['cost']:.4f}")
    print("==================================================================")
    print("Lưu báo cáo chi tiết tại: data/evaluation_report.json")

if __name__ == "__main__":
    run_evaluation()