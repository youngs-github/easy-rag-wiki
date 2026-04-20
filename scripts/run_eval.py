#!/usr/bin/env python3
"""运行RAG评估

加载评估测试用例，执行评估，输出评估报告。
"""

import os
import sys
import json
import argparse

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from evaluation import RAGEvaluator, EvalSample


def load_eval_samples(json_path: str) -> list:
    """加载评估测试用例"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for item in data:
        sample = EvalSample(
            question=item.get("question", ""),
            ground_truth=item.get("ground_truth", ""),
            expected_titles=item.get("expected_titles", []),
            domain=item.get("domain", ""),
            source_doc_id=item.get("source_doc_id", ""),
        )
        samples.append(sample)

    return samples


def main():
    parser = argparse.ArgumentParser(description="运行RAG评估")
    parser.add_argument(
        "--samples",
        type=str,
        default=None,
        help="评估测试用例文件路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="评估结果输出路径",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="限制评估样本数量（用于快速测试）",
    )

    args = parser.parse_args()

    samples_path = args.samples or os.path.join(
        settings.BASE_DIR, "evaluation", "data", "eval_samples.json"
    )
    output_path = args.output or os.path.join(
        settings.BASE_DIR, "evaluation", "data", "eval_results.json"
    )

    print("=" * 50)
    print("RAG系统评估")
    print("=" * 50)

    # 加载评估样本
    if not os.path.exists(samples_path):
        print(f"评估测试用例不存在: {samples_path}")
        print("请先运行: python scripts/generate_eval.py")
        sys.exit(1)

    samples = load_eval_samples(samples_path)
    print(f"加载 {len(samples)} 个评估样本")

    # 限制样本数量
    if args.limit:
        samples = samples[: args.limit]
        print(f"限制评估前 {args.limit} 个样本")

    # 运行评估
    evaluator = RAGEvaluator()
    metrics, results = evaluator.evaluate_dataset(samples)

    # 打印报告
    evaluator.print_metrics(metrics)

    # 保存结果
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    output_data = {
        "metrics": metrics,
        "results": [
            {
                "question": r.question,
                "answer": r.answer[:200],
                "ground_truth": r.ground_truth[:200],
                "faithfulness": r.faithfulness,
                "relevance": r.relevance,
                "completeness": r.completeness,
                "conciseness": r.conciseness,
                "answer_coverage": r.answer_coverage,
                "context_precision": r.context_precision,
                "context_recall": r.context_recall,
                "hit_rate": r.hit_rate,
                "retrieval_accuracy": r.retrieval_accuracy,
                "mrr": r.mrr,
                "ndcg": r.ndcg,
                "retrieved_titles": r.retrieved_titles,
                "domain": r.domain,
                "latency_ms": r.latency_ms,
            }
            for r in results
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n评估结果已保存: {output_path}")


if __name__ == "__main__":
    main()
