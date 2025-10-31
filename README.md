# 个人知识库助手项目

## 1、项目背景介绍

本项目是一个基于 LangChain 的 RAG 系统的代码仓库，实现了一个完整的检索增强生成系统。

## 二、运行环境

### 1、环境依赖

**创建 Conda 环境并安装依赖项**

- python>=3.10.19

```shell
# 创建 Conda 环境
conda create -n llm2 python==3.10.19
# 激活 Conda 环境
conda activate llm2
# 安装依赖项
pip install -r requirements.txt
```

## 三、应用详解

### 1、核心架构

整个 RAG 过程包括如下操作：

1.用户提出问题 Query

2.加载和读取知识库文档  

3.对知识库文档进行分割  

4.对分割后的知识库文本向量化并存入向量库建立索引 

5.对问句 Query 向量化  

6.在知识库文档向量中匹配出与问句 Query 向量最相似的 top k 个（Multi-Query + BM25/retriever + RRF + CrossEncoder）

7.匹配出的知识库文本文本作为上下文 Context 和问题⼀起添加到 prompt 中   

8.提交给 LLM 生成回答 Answer



