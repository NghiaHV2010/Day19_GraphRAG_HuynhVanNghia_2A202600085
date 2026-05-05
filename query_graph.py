import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from pydantic import BaseModel, Field
from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Schema for extracting entities from User's Question
class EntitiesInQuery(BaseModel):
    entities: List[str] = Field(description="Danh sách các tên thực thể (Node) chính cần tìm kiếm trong cơ sở dữ liệu đồ thị, dựa trên câu hỏi của người dùng.")

class GraphRAGQueryEngine:
    def __init__(self):
        self.uri = os.getenv("NEO4J_URI")
        self.user = os.getenv("NEO4J_USERNAME")
        self.password = os.getenv("NEO4J_PASSWORD")
        self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        
        # LLMs
        self.extraction_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.synthesis_llm = ChatOpenAI(model="gpt-4o", temperature=0)
        
    def extract_entities_from_query(self, query: str) -> List[str]:
        """Bước 1 & 2: Nhận diện thực thể trong câu hỏi để Entity Linking"""
        print(f"\n[1] Lấy thực thể neo (Anchor nodes) từ câu hỏi: '{query}'")
        llm_structured = self.extraction_llm.with_structured_output(EntitiesInQuery)
        prompt = PromptTemplate.from_template(
            "Trích xuất các thực thể cốt lõi từ câu hỏi sau để tìm kiếm trong Graph Database.\n"
            "Chỉ lấy danh từ chính, ưu tiên tên công ty, nhân vật, công nghệ.\n"
            "Câu hỏi: {query}"
        )
        chain = prompt | llm_structured
        result = chain.invoke({"query": query})
        print(f"   => Anchor Entities: {result.entities}")
        return result.entities

    def retrieve_subgraph(self, entities: List[str], depth: int = 2):
        """Bước 3: Graph Traversal (BFS) truy xuất context đa bước trên Neo4j"""
        print(f"\n[2] Duyệt đồ thị (Graph Traversal BFS) độ sâu {depth} hops với các entities: {entities}")
        if not entities:
            return []
            
        with self.driver.session() as session:
            # Query Cypher duyệt độ sâu biến thiên từ 1 đến `depth`
            # Bất kỳ Node nào khớp/gần khớp với entities trong mảng đều được tính là start node.
            # Dùng toán tử đổi chuỗi về in thường (toLower) để fuzzy match Entity Linking đơn giản
            cypher_query = f"""
            UNWIND $entities AS q_entity
            MATCH path = (n:Entity)-[*1..{depth}]-(m:Entity)
            WHERE toLower(n.name) CONTAINS toLower(q_entity)
            UNWIND relationships(path) AS rel
            RETURN DISTINCT startNode(rel).name AS subject, type(rel) AS relation, endNode(rel).name AS object
            LIMIT 100
            """
            result = session.run(cypher_query, entities=entities)
            triples = [{"subject": record["subject"], "relation": record["relation"], "object": record["object"]} for record in result]
            
        print(f"   => Trích xuất được {len(triples)} quan hệ liền kề/đa bước (Subgraphs).")
        return triples

    def textualize_subgraph(self, triples) -> str:
        """Bước 4: Textualization - Biến Tripes thành ngôn ngữ tự nhiên"""
        print("\n[3] Bắt đầu Textualization...")
        text_context = []
        for t in triples:
            sub = t['subject']
            rel = t['relation'].replace('_', ' ').lower()
            obj = t['object']
            text_context.append(f"{sub} {rel} {obj}.")
            
        final_text = "\n".join(text_context)
        # In preview vài dòng
        preview = final_text[:150] + "..." if len(final_text) > 150 else final_text
        print(f"   => Context dạng text: \n{preview}")
        return final_text

    def synthesize_answer(self, query: str, context_text: str):
        """Bước 5: Tổng hợp câu trả lời cuối cùng từ LLM thông qua Subgraph context"""
        print("\n[4] Khởi động LLM Synthesize câu trả lời...")
        base_prompt = PromptTemplate.from_template(
            "Bạn là một trợ lý ảo thông minh. Dựa vào những dữ kiện từ cơ sở dữ liệu đồ thị tri thức (Graph Database) được cung cấp dưới đây, hãy trả lời câu hỏi của người dùng một cách chính xác.\n"
            "Nếu context không chứa đủ thông tin để trả lời, hãy nói 'Tôi không có đủ thông tin từ đồ thị tri thức để trả lời câu hỏi này.'\n\n"
            "Ngữ cảnh từ GraphRAG:\n"
            "{context}\n\n"
            "Câu hỏi: {query}\n"
            "Trả lời:"
        )
        chain = base_prompt | self.synthesis_llm
        result = chain.invoke({"query": query, "context": context_text})
        
        print("\n========= PHẢN HỒI TỪ GRAPHRAG =========")
        print(result.content)
        print("========================================")
        return result.content
        
    def close(self):
        self.driver.close()

if __name__ == "__main__":
    # Test Query với câu hỏi đa bước (Multi-hop Query)
    test_question = "Sản phẩm ChatGPT được tạo ra bởi ai và người sáng lập công ty đó là những nhân vật nào?"
    
    engine = GraphRAGQueryEngine()
    try:
        # Pipeline chuẩn GraphRAG
        anchor_entities = engine.extract_entities_from_query(test_question)
        subgraph = engine.retrieve_subgraph(anchor_entities, depth=2)
        text_context = engine.textualize_subgraph(subgraph)
        answer = engine.synthesize_answer(test_question, text_context)
    finally:
        engine.close()