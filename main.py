#!/usr/bin/env python3
"""中文百科RAG应用 - 主入口

支持交互式查询、单次查询、批量查询、API服务模式。
"""

import os
import sys
import argparse
import json
import logging
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

from config.settings import settings
from rag import RAGEngine, QueryResult


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_result(result: QueryResult, verbose: bool = False):
    """打印查询结果"""
    print("\n" + "=" * 60)
    print(f"查询: {result.query}")
    if result.corrected_query != result.query:
        print(f"纠错后: {result.corrected_query}")
    if result.expanded_queries:
        print(f"扩展查询: {result.expanded_queries[:3]}")
    print("=" * 60)

    if result.answer:
        print("\n【回答】")
        print(result.answer)

    if verbose and result.results:
        print("\n【检索结果】")
        for i, r in enumerate(result.results, 1):
            print(f"\n--- 结果 {i} ---")
            print(f"标题: {r.title}")
            print(f"领域: {r.domain}")
            print(f"分类: {r.category}")
            print(f"相关度: {r.score:.4f}")
            if r.rerank_score:
                print(f"重排序分数: {r.rerank_score:.4f}")
            print(f"内容片段: {r.content[:200]}...")

    if result.audio_path:
        print(f"\n语音文件: {result.audio_path}")

    print("\n" + "=" * 60)


def interactive_mode(engine: RAGEngine, verbose: bool = False):
    """交互式查询模式"""
    print("\n=== 中文百科RAG系统 ===")
    print("输入您的问题，输入 'quit' 或 'exit' 退出\n")

    while True:
        try:
            query = input("请输入问题: ").strip()

            if not query:
                continue

            if query.lower() in ["quit", "exit", "q"]:
                print("再见！")
                break

            result = engine.query(
                question=query,
                top_k=5,
                generate_answer=True,
            )

            print_result(result, verbose)

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"查询出错: {e}")
            import traceback

            traceback.print_exc()


def single_query_mode(engine: RAGEngine, query: str, verbose: bool = False):
    """单次查询模式"""
    result = engine.query(
        question=query,
        top_k=5,
        generate_answer=True,
    )
    print_result(result, verbose)


def batch_query_mode(engine: RAGEngine, queries: list, verbose: bool = False):
    """批量查询模式"""
    for i, query in enumerate(queries, 1):
        print(f"\n\n【查询 {i}/{len(queries)}】")
        result = engine.query(
            question=query,
            top_k=5,
            generate_answer=True,
        )
        print_result(result, verbose)


class RAGHTTPHandler(BaseHTTPRequestHandler):
    """HTTP请求处理器"""

    engine = None

    def do_POST(self):
        """处理POST请求"""
        if self.path == "/query":
            self._handle_query()
        elif self.path == "/t2v":
            self._handle_t2v()
        else:
            self.send_error(404)

    def _handle_query(self):
        """处理查询请求"""
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        try:
            data = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        query = data.get("query", "")
        top_k = data.get("top_k", 5)
        enable_t2v = data.get("enable_t2v", False)
        enable_sparse = data.get("enable_sparse", True)

        if not query:
            self.send_error(400, "Missing 'query' field")
            return

        try:
            result = self.engine.query(
                question=query,
                top_k=top_k,
                enable_t2v=enable_t2v,
                enable_sparse=enable_sparse,
                generate_answer=True,
            )

            response = {
                "query": result.query,
                "corrected_query": result.corrected_query,
                "rewritten_queries": result.expanded_queries,
                "hyde_answer": result.hyde_answer,
                "answer": result.answer,
                "sources": [
                    {
                        "doc_id": r.doc_id,
                        "title": r.title,
                        "category": r.category,
                        "domain": r.domain,
                        "score": r.score,
                        "rerank_score": r.rerank_score,
                        "content": r.content[:200],
                    }
                    for r in result.results
                ],
                "audio_path": result.audio_path,
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode("utf-8"))

        except Exception as e:
            self.send_error(500, str(e))

    def _handle_t2v(self):
        """处理语音合成请求"""
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        try:
            data = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        text = data.get("text", "")
        model = data.get("model", settings.OPENAI_T2V_MODEL)

        if not text:
            self.send_error(400, "Missing 'text' field")
            return

        try:
            from utils import TTSEngine

            tts = TTSEngine()
            result = tts.synthesize(text)

            audio_path = None
            duration = 0.0
            if isinstance(result, dict):
                audio_path = result.get("audio_path")
                duration = result.get("duration", 0.0)

            response = {
                "audio_path": audio_path,
                "duration": duration,
                "model": model,
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode("utf-8"))

        except Exception as e:
            self.send_error(500, str(e))

    def log_message(self, format, *args):
        """覆盖日志格式"""
        print(f"[API] {format % args}")


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """多线程HTTP服务器，支持并发请求"""

    daemon_threads = True


def server_mode(engine: RAGEngine, host: str = "0.0.0.0", port: int = 8000):
    """API服务模式"""
    RAGHTTPHandler.engine = engine
    server = ThreadingHTTPServer((host, port), RAGHTTPHandler)
    print(f"RAG API服务已启动: http://{host}:{port}")
    print("  POST /query  - 查询接口")
    print("  POST /t2v    - 语音合成接口")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="中文百科RAG应用")
    parser.add_argument(
        "mode",
        nargs="?",
        default="interactive",
        choices=["interactive", "query", "batch", "server"],
        help="运行模式",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        help="单次查询内容",
    )
    parser.add_argument(
        "-f",
        "--file",
        type=str,
        help="批量查询文件路径",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="显示详细检索结果",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="禁用Cross-Encoder重排序",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="返回结果数量",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="API服务监听地址",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="API服务监听端口",
    )

    args = parser.parse_args()

    # 初始化引擎
    print("正在初始化RAG引擎...")
    engine = RAGEngine(use_cross_encoder=not args.no_rerank)

    try:
        engine.initialize()
    except Exception as e:
        print(f"初始化失败: {e}")
        print("请确保:")
        print("  1. Milvus服务已启动")
        print("  2. 已运行 init_db.py 初始化数据")
        sys.exit(1)

    # 根据模式执行
    if args.mode == "interactive":
        interactive_mode(engine, args.verbose)

    elif args.mode == "query":
        if not args.query:
            print("错误: 查询模式需要使用 -q 参数指定查询内容")
            sys.exit(1)
        single_query_mode(engine, args.query, args.verbose)

    elif args.mode == "batch":
        if not args.file:
            print("错误: 批量模式需要使用 -f 参数指定查询文件")
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8") as f:
            queries = [line.strip() for line in f if line.strip()]
        batch_query_mode(engine, queries, args.verbose)

    elif args.mode == "server":
        server_mode(engine, args.host, args.port)


if __name__ == "__main__":
    main()
