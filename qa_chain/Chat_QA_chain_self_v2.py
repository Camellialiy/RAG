from langchain_core.prompts.prompt import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from langchain_core.load import dumps, loads
from langchain_core.documents import Document
import sys, re
sys.path.append('/root/project_v2')
from qa_chain.model_to_llm import model_to_llm
from qa_chain.get_vectordb import get_vectordb
from crossencoder.get_crossencoder import get_crossencoder


class Chat_QA_chain_self:
    """
    多轮 Hybrid-RAG 问答链
    支持：
    - Multi-Query Query Expansion
    - Hybrid Retrieval (BM25 + VectorDB)
    - 双层 RRF 融合
    - Cross-Encoder 重排序
    - 多轮对话记忆
    """

    # 默认问答模板
    default_template_rq = """使用以下上下文来回答最后的问题。
    如果你不知道答案，就说你不知道，不要编造答案。
    最多使用三句话，并在回答最后说“谢谢你的提问！”。
    {context}
    问题: {query}
    有用的回答:"""

    # multi-query 模板
    multi_query_default_template = """请生成五个不同的用户问题版本，以便从知识库中检索到相关信息。
    通过多种角度重新表述问题，以弥补语义检索的不足。每个版本用换行符分隔。
    原始问题: {query}"""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        top_k: int = 4,
        chat_history: list = [],
        file_path: str = None,
        persist_path: str = None,
        appid: str = None,
        api_key: str = None,
        Spark_api_secret: str = None,
        Wenxin_secret_key: str = None,
        embedding="openai",
        embedding_key=None,
        template=default_template_rq,
        multi_query_template=multi_query_default_template
    ):
        self.model = model
        self.temperature = temperature
        self.top_k = top_k
        self.chat_history = chat_history
        self.file_path = file_path
        self.persist_path = persist_path
        self.appid = appid
        self.api_key = api_key
        self.Spark_api_secret = Spark_api_secret
        self.Wenxin_secret_key = Wenxin_secret_key
        self.embedding = embedding
        self.embedding_key = embedding_key
        self.template = template
        self.multi_query_template = multi_query_template

        # 初始化组件
        self.vectordb = get_vectordb(self.file_path, self.persist_path, self.embedding, self.embedding_key)
        self.llm = model_to_llm(self.model, self.temperature, self.appid, self.api_key, self.Spark_api_secret, self.Wenxin_secret_key)
        self.reranker = get_crossencoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        # Multi-query prompt
        self.multi_query_prompt = PromptTemplate(input_variables=["query"], template=self.multi_query_template)
        self.generate_queries = (
            self.multi_query_prompt
            | self.llm
            | StrOutputParser()
            | (lambda x: [q.strip() for q in x.split("\n") if q.strip()])
        )

        # 向量检索器
        self.vector_retriever = self.vectordb.as_retriever(search_type="similarity", search_kwargs={"k": self.top_k})

        # BM25检索器
        if hasattr(self.vectordb, "get"):
            data = self.vectordb.get(include=["metadatas", "documents"])
            all_docs = [Document(page_content=d, metadata=m) for d, m in zip(data["documents"], data["metadatas"])]
        else:
            all_docs = []
        if len(all_docs) > 0:
            self.bm25_retriever = BM25Retriever.from_documents(all_docs)
            self.bm25_retriever.k = self.top_k
        else:
            self.bm25_retriever = None

        # QA Prompt
        self.qa_prompt = PromptTemplate(input_variables=["context", "query"], template=self.template)
        self.rag_chain = self.qa_prompt | self.llm | StrOutputParser()


    # ============ 工具函数 ============ #
    def reciprocal_rank_fusion(self, results: list[list], k=60):
        """RRF 融合多个排序列表"""
        fused_scores = {}
        for docs in results:
            for rank, doc in enumerate(docs):
                doc_str = dumps(doc)
                fused_scores[doc_str] = fused_scores.get(doc_str, 0) + 1 / (rank + k)
        reranked = [loads(doc) for doc, _ in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)]
        return reranked

    def cross_encoder_rerank(self, query, docs, top_k=5):
        """交叉编码器重排"""
        if not docs:
            return []
        pairs = [(query, d.page_content) for d in docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [d.page_content for d, _ in ranked[:top_k]]

    def clear_history(self):
        """清空历史记录"""
        self.chat_history.clear()
        return []

    def change_history_length(self, history_len: int = 1):
        """保留最近几轮对话"""
        n = len(self.chat_history)
        return self.chat_history[n - history_len :]

    # ============ 主方法 ============ #
    def answer(self, question: str = None, temperature=None, top_k=None):
        """核心问答方法"""
        if not question or len(question.strip()) == 0:
            return "", self.chat_history

        if temperature is None:
            temperature = self.temperature
        if top_k is None:
            top_k = self.top_k

        # Step 1: 加入历史上下文
        history_context = " ".join([f"用户: {q} 回答: {a}" for q, a in self.chat_history[-3:]])  # 可调整窗口
        enriched_query = f"{history_context} 当前问题: {question}" if history_context else question

        # Step 2: 生成 Multi-Query
        queries = self.generate_queries.invoke({"query": enriched_query})

        # Step 3: 对每个 query 执行 Hybrid Retrieval + RRF
        all_query_results = []
        for q in queries:
            vector_docs = self.vector_retriever.invoke(q)
            bm25_docs = self.bm25_retriever.invoke(q) if self.bm25_retriever else []
            query_fused = self.reciprocal_rank_fusion([vector_docs, bm25_docs])
            all_query_results.append(query_fused)

        # Step 4: 融合多 query 结果（第二层 RRF）
        fused_results = self.reciprocal_rank_fusion(all_query_results)

        # Step 5: Cross-Encoder rerank
        reranked_docs = self.cross_encoder_rerank(question, fused_results, top_k=top_k)

        # Step 6: 构造上下文并生成答案
        context = "\n".join(reranked_docs)
        qa_input = {"context": context, "query": question}
        answer = self.rag_chain.invoke(qa_input)

        # Step 7: 更新对话历史
        answer = re.sub(r"\\n", "<br/>", answer)
        self.chat_history.append((question, answer))

        return answer, self.chat_history
