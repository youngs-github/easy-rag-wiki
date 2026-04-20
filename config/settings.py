"""中文百科RAG应用配置模块"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """应用配置"""

    # Milvus 配置
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: int = int(os.getenv("MILVUS_PORT", "19530"))
    MILVUS_COLLECTION_NAME: str = os.getenv("MILVUS_COLLECTION_NAME", "wiki_documents")

    # Ollama 配置
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "quentinz/bge-base-zh-v1.5")
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "768"))

    # Embedding 安全配置
    EMBEDDING_MAX_TEXT_LENGTH: int = int(os.getenv("EMBEDDING_MAX_TEXT_LENGTH", "300"))
    EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "20"))
    EMBEDDING_FALLBACK_TEXT_LENGTH: int = int(
        os.getenv("EMBEDDING_FALLBACK_TEXT_LENGTH", "150")
    )

    # LLM 配置（OpenAI 兼容接口 - 远程，用于最终回答生成）
    OPENAI_URL: str = os.getenv("OPENAI_URL", "https://api.minimaxi.com/v1")
    OPENAI_KEY: str = os.getenv("OPENAI_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "MiniMax-M2.7")

    # 本地 LLM 配置（Ollama - 用于路由/改写等轻量任务）
    LOCAL_LLM_URL: str = os.getenv("LOCAL_LLM_URL", "http://localhost:11434/v1")
    LOCAL_LLM_MODEL: str = os.getenv("LOCAL_LLM_MODEL", "qwen2.5:3b")
    USE_REMOTE_LLM: bool = os.getenv("USE_REMOTE_LLM", "true").lower() == "true"

    # 稀疏向量配置
    SPARSE_WEIGHT: float = float(os.getenv("SPARSE_WEIGHT", "0.4"))
    SPARSE_ENABLED: bool = os.getenv("SPARSE_ENABLED", "true").lower() == "true"
    SPARSE_DIM: int = int(os.getenv("SPARSE_DIM", "25000271"))

    # 重排序配置
    VECTOR_WEIGHT: float = float(os.getenv("VECTOR_WEIGHT", "0.6"))
    HF_ENDPOINT: str = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")

    # Cross-Encoder 重排序配置
    CROSS_ENCODER_MODEL: str = os.getenv(
        "CROSS_ENCODER_MODEL", "BAAI/bge-reranker-v2-m3"
    )
    CROSS_ENCODER_MAX_LENGTH: int = int(os.getenv("CROSS_ENCODER_MAX_LENGTH", "512"))

    # T2V 语音合成配置
    ENABLE_T2V: bool = os.getenv("ENABLE_T2V", "false").lower() == "true"
    OPENAI_T2V_URL: str = os.getenv(
        "OPENAI_T2V_URL", "https://api.minimaxi.com/v1/t2a_v2"
    )
    OPENAI_T2V_MODEL: str = os.getenv("OPENAI_T2V_MODEL", "speech-2.8-hd")
    OPENAI_T2V_KEY: str = os.getenv("OPENAI_T2V_KEY", "")

    # 检索配置
    VECTOR_RETRIEVAL_COUNT: int = int(os.getenv("VECTOR_RETRIEVAL_COUNT", "20"))
    COMPRESSION_MAX_LENGTH: int = int(os.getenv("COMPRESSION_MAX_LENGTH", "200"))

    # LLM 推理配置
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))
    LLM_TIMEOUT: int = int(os.getenv("LLM_TIMEOUT", "60"))
    # 路由专用超时（需求要求>10s降级为关键词匹配）
    ROUTE_TIMEOUT: int = int(os.getenv("ROUTE_TIMEOUT", "10"))

    # IVF_FLAT 索引配置
    IVF_NLIST: int = int(os.getenv("IVF_NLIST", "2048"))
    IVF_NPROBE: int = int(os.getenv("IVF_NPROBE", "64"))

    # 数据目录
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR: str = os.getenv("DATA_DIR", os.path.join(BASE_DIR, "data"))
    RAW_DIR: str = os.path.join(DATA_DIR, "raw")
    PROCESSED_DIR: str = os.path.join(DATA_DIR, "processed")
    EMBEDDINGS_DIR: str = os.path.join(DATA_DIR, "embeddings")

    # 分块配置
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "400"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    MIN_CHUNK_SIZE: int = 100  # 过短的页面过滤阈值

    # 评估配置
    EVAL_DOMAINS = ["自然科学", "人文社科", "技术工程", "地理旅游", "生活百科"]

    # 领域关键词映射（公共配置，wiki_loader / parse_wiki_xml 共用）
    DOMAIN_KEYWORDS = {
        "自然科学": [
            "物理",
            "化学",
            "生物",
            "天文",
            "数学",
            "地理学",
            "地质",
            "气象",
            "海洋",
            "生态",
            "植物",
            "动物",
            "矿物",
            "遗传",
            "量子",
            "相对论",
            "进化",
            "基因",
            "细胞",
            "原子",
            "分子",
            "力学",
            "光学",
            "电磁",
        ],
        "人文社科": [
            "历史",
            "哲学",
            "文学",
            "艺术",
            "语言",
            "宗教",
            "社会",
            "政治",
            "经济",
            "法律",
            "心理",
            "教育",
            "文化",
            "考古",
            "人类学",
            "社会学",
            "思想",
            "主义",
            "王朝",
            "帝国",
            "朝代",
            "战争",
        ],
        "技术工程": [
            "计算机",
            "电子",
            "机械",
            "建筑",
            "航空",
            "航天",
            "通信",
            "软件",
            "硬件",
            "网络",
            "编程",
            "算法",
            "数据库",
            "人工",
            "智能",
            "工程",
            "制造",
            "材料",
            "能源",
            "电力",
            "交通",
            "半导体",
            "互联网",
        ],
        "地理旅游": [
            "国家",
            "城市",
            "省份",
            "景区",
            "景点",
            "旅游",
            "山",
            "河",
            "湖",
            "海",
            "岛",
            "半岛",
            "沙漠",
            "平原",
            "高原",
            "盆地",
            "峡谷",
            "瀑布",
            "温泉",
            "世界遗产",
        ],
        "生活百科": [
            "健康",
            "饮食",
            "运动",
            "医学",
            "疾病",
            "药物",
            "营养",
            "养生",
            "烹饪",
            "茶",
            "酒",
            "水果",
            "蔬菜",
            "中药",
            "疫苗",
            "美容",
            "家居",
            "宠物",
            "园艺",
            "免疫",
            "维生素",
        ],
    }


settings = Settings()
