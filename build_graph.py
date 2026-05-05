import os
import json
import networkx as nx
import matplotlib.pyplot as plt
from neo4j import GraphDatabase
from dotenv import load_dotenv
import warnings

# Tắt các cảnh báo matplotlib không cần thiết
warnings.filterwarnings("ignore")

load_dotenv()

def build_networkx_graph(triples):
    print("1. Bắt đầu build prototype với NetworkX...")
    G = nx.DiGraph()
    for t in triples:
        G.add_edge(t["subject"], t["object"], label=t["relation"])
    
    print(f"   => Graph in-memory có {G.number_of_nodes()} nodes và {G.number_of_edges()} edges.")
    
    # Visualize đồ thị
    plt.figure(figsize=(16, 12))
    pos = nx.spring_layout(G, k=0.5, iterations=50) # Dàn đều các node
    
    nx.draw(G, pos, with_labels=True, node_size=1500, node_color="lightblue", 
            font_size=8, font_weight="bold", edge_color="gray", arrows=True)
    
    # Trích xuất label của cạnh
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7)
    
    plt.title("Tech Company Knowledge Graph - NetworkX Prototype")
    
    out_path = os.path.join("data", "networkx_graph.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   => Đã lưu file visualization (hình ảnh) tại: {out_path}")

def ingest_to_neo4j(triples):
    print("\n2. Bắt đầu đẩy dữ liệu vào Neo4j...")
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    
    if not uri or not password or "your_neo4j" in password:
        print("   => Thiết lập Neo4j chưa hợp lệ. Bỏ qua Ingestion...")
        return
        
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        
        # Gom nhóm triples theo Label của Cạnh (relation) để tiết kiệm truy vấn
        # Vì Cypher yêu cầu chỉ định cứng relation string dạng [:RELATION] thay vì dùng biến parameter
        grouped_triples = {}
        for t in triples:
            # Xử lý dọn dẹp chuỗi relation để hợp chuẩn Cypher
            rel = str(t["relation"]).replace(" ", "_").replace("-", "_").upper()
            rel = "".join(c for c in rel if c.isalnum() or c == "_")
            if not rel:
                rel = "RELATED_TO"
            
            if rel not in grouped_triples:
                grouped_triples[rel] = []
            grouped_triples[rel].append(t)
            
        def setup_index(tx):
            tx.run("CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)")
            
        def insert_data(tx, rel_type, data):
            query = f"""
            UNWIND $data AS t
            MERGE (s:Entity {{name: t.subject}})
            MERGE (o:Entity {{name: t.object}})
            MERGE (s)-[:{rel_type}]->(o)
            """
            tx.run(query, data=data)
            
        with driver.session() as session:
            # Bước 1: Tạo Index giúp duyệt Graph và Entity Search nhanh hơn
            session.execute_write(setup_index)
            print("   => Đã setup/kiểm tra graph Database Index.")
            
            # Bước 2: Ingest dữ liệu (Deduplication được xử lý tự động nhờ từ khóa MERGE thay cho CREATE)
            for rel_type, data in grouped_triples.items():
                session.execute_write(insert_data, rel_type, data)
                print(f"   => Đã nạp thành công Batch quan hệ: {rel_type} ({len(data)} bản ghi).")
                
        driver.close()
        print("   => Dữ liệu đã Scale & cập nhật thành công lên Neo4j!")
        
    except Exception as e:
        print(f"   => Lỗi khi kết nối hoặc đẩy dữ liệu vào Neo4j: {e}")

if __name__ == "__main__":
    input_file = os.path.join("data", "extracted_triples.json")
    if not os.path.exists(input_file):
        print(f"Không tìm thấy file {input_file}, hãy chạy Phase 3 trước.")
    else:
        with open(input_file, "r", encoding="utf-8") as f:
            triples = json.load(f)
            
        build_networkx_graph(triples)
        ingest_to_neo4j(triples)
