from langchain_core.prompts.prompt import PromptTemplate
# from langchain.chains.retrieval import create_retrieval_chain
# from langchain.chains.combine_documents import create_stuff_documents_chain
# from langchain_classic.tools.retriever import create_retriever_tool
# from langgraph.graph import MessagesState
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from langchain_core.load import dumps, loads
from langchain_core.documents import Document
from operator import itemgetter
import sys
sys.path.append("../")
from qa_chain.model_to_llm import model_to_llm
from qa_chain.get_vectordb import get_vectordb
from crossencoder.get_crossencoder import get_crossencoder
import sys
import re

class QA_chain_self():
    """
    Hybrid-RAG 问答链
    支持 Multi-Query + Hybrid Retrieval (BM25 + VectorDB) + Cross-Encoder Reranking
    - model：调用的模型名称
    - temperature：温度系数，控制生成的随机性
    - top_k：返回检索的前k个相似文档
    - file_path：建库文件所在路径
    - persist_path：向量数据库持久化路径
    - appid：星火需要输入
    - api_key：所有模型都需要
    - Spark_api_secret：星火秘钥
    - Wenxin_secret_key：文心秘钥
    - embeddings：使用的embedding模型  
    - embedding_key：使用的embedding模型的秘钥（智谱或者OpenAI）
    - template：可以自定义提示模板，没有输入则使用默认的提示模板default_template_rq    
    """

    #基于召回结果和 query 结合起来构建的 prompt使用的默认提示模版
    default_template_rq = """使用以下上下文来回答最后的问题。如果你不知道答案，就说你不知道，不要试图编造答
    案。最多使用三句话。尽量使答案简明扼要。总是在回答的最后说“谢谢你的提问！”。
    {context}
    问题: {query}
    有用的回答:"""

    # ==================== #
    # 优化 multi_query与RAG-Fusion
    # ==================== #
    multi_query_default_template = """请生成五个不同的用户问题版本，以从向量数据库中检索相关文档。
    通过提供用户问题的多种视角，帮助用户克服基于距离的相似性搜索的一些局限性。请用换行符分隔这些替代问题。
    原始问题: {query}"""

    def __init__(self, model:str, temperature:float=0.0, top_k:int=4,  file_path:str=None, persist_path:str=None, appid:str=None, api_key:str=None, Spark_api_secret:str=None,Wenxin_secret_key:str=None, embedding = "openai",  embedding_key = None, template=default_template_rq, multi_query_template=multi_query_default_template):
        self.model = model
        self.temperature = temperature
        self.top_k = top_k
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
        self.vectordb = get_vectordb(self.file_path, self.persist_path, self.embedding,self.embedding_key)
        self.llm = model_to_llm(self.model, self.temperature, self.appid, self.api_key, self.Spark_api_secret,self.Wenxin_secret_key)

        # ============ 构建 Multi-query Prompt ============
        self.multi_query_prompt = PromptTemplate(input_variables=["query"], template=self.multi_query_template)
        self.generate_queries = (
            self.multi_query_prompt
            | self.llm
            | StrOutputParser()
            | (lambda x: [q.strip() for q in x.split("\n") if q.strip()])
        )

        # ============ Retriever 构建 ============
        # 向量检索器
        self.vector_retriever = self.vectordb.as_retriever(search_type="similarity", search_kwargs={"k": self.top_k})
        # BM25 检索器（从向量库提取文档）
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

        # ============ Cross-Encoder 重排序器 ============
        self.reranker = get_crossencoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        # ============ Prompt Template ============
        self.qa_chain_prompt = PromptTemplate(
            input_variables=["context", "query"],
            template=self.template
        )

        # ============ RAG Chain ============
        self.rag_chain = (
            self.qa_chain_prompt 
            | self.llm 
            | StrOutputParser()
        )
        # self.bm25_retriever = BM25Retriever.from_documents(self.vectordb.get()['documents'])
        # self.base_retriever = self.vectordb.as_retriever(search_type="similarity", search_kwargs={'k': self.top_k})
        # self.bm25_retriever.k = self.top_k

        # self.retriever = EnsembleRetriever(
        #     retrievers=[self.base_retriever, self.bm25_retriever],
        #     weights=[0.6, 0.4]  # 可调
        # )
        # self.multi_query_prompt = PromptTemplate(input_variables=["query"],template=self.multi_query_template)
        # self.generate_queries = (self.multi_query_prompt 
        #                     | self.llm
        #                     | StrOutputParser() 
        #                     | (lambda x: [q.strip() for q in x.split("\n") if q.strip()]))
        # self.retrieval_chain = self.generate_queries | self.retriever.map() | self.reciprocal_rank_fusion        
        # self.qa_chain_prompt = PromptTemplate(input_variables=["context","query"],template=self.template)
        # self.rag_chain = ({"context": self.retrieval_chain, 
        #                 "query": itemgetter("query")} 
        #                 | self.qa_chain_prompt
        #                 | self.llm
        #                 | StrOutputParser())

    # ======================== 工具函数 ========================
    # def get_unique_union(self, documents: list[list]):
    #     """ Unique union of retrieved docs """
    #     flattened_docs = [dumps(doc) for sublist in documents for doc in sublist]
    #     unique_docs = list(set(flattened_docs))
    #     return [loads(doc) for doc in unique_docs]
    
    # ======================== 工具函数 ========================
    def reciprocal_rank_fusion(self, results: list[list], k=60):
        """ Reciprocal_rank_fusion that takes multiple lists of ranked documents 
            and an optional parameter k used in the RRF formula """
        
        fused_scores = {}

        for docs in results:
            for rank, doc in enumerate(docs):
                doc_str = dumps(doc)
                if doc_str not in fused_scores:
                    fused_scores[doc_str] = 0
                fused_scores[doc_str] += 1 / (rank + k)

        # reranked_results = [
        #     (loads(doc), score)
        #     for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        # ]

        reranked_results = [
            loads(doc)
            for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        ]

        return reranked_results
    
    def cross_encoder_rerank(self, query, docs, top_k=5):
        if not docs:
            return []
        pairs = [(query, d.page_content) for d in docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [d.page_content for d, _ in ranked[:top_k]]
           
    def answer(self, question:str=None, temperature = None, top_k = 4):
        """"
        核心方法，调用问答链
        arguments: 
        - question：用户提问
        """

        if not question or len(question.strip()) == 0:
            return "请输入有效问题。"

        if temperature is None:
            temperature = self.temperature
        if top_k is None:
            top_k = self.top_k

        # Step 1: Multi-query 生成
        queries = self.generate_queries.invoke({"query": question})

        # Step 2: 对每个 query 进行混合检索
        all_query_results = []
        for q in queries:
            vector_docs = self.vector_retriever.invoke(q)
            bm25_docs = self.bm25_retriever.invoke(q) if self.bm25_retriever else []
            query_fused = self.reciprocal_rank_fusion([vector_docs, bm25_docs])
            all_query_results.append(query_fused)

        # Step 3: 层间 RRF（融合多query结果）
        fused_results = self.reciprocal_rank_fusion(all_query_results)

        # Step 4: Cross-Encoder rerank
        reranked_docs = self.cross_encoder_rerank(question, fused_results, top_k=top_k)

        # Step 5: QA Prompt + LLM
        context = "\n".join([doc for doc in reranked_docs])
        qa_input = {"context": context, "query": question}
        result = self.rag_chain.invoke(qa_input)

        return result   
