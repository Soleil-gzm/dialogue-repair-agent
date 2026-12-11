"""agent.rag — 轻量 RAG 包：Ollama embedding + numpy 余弦检索。

模块说明：
  - embedding 生成走 Ollama /api/embeddings。
  - 向量库存储：numpy .npy 持久化 + jsonl 元数据。
  - 检索：余弦相似度 top-k。
  - 接入方式：/repair 可传 use_rag + top_k，runtime 使用 RAGAugmenter。
"""

from .store import VectorStore, DialogueChunk, RAGAugmenter
from .embed import OllamaEmbedder

__all__ = ["VectorStore", "DialogueChunk", "RAGAugmenter", "OllamaEmbedder"]
