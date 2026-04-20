#!/usr/bin/env python3
"""下载Wikipedia中文数据

从 https://dumps.wikimedia.org/zhwiki/ 下载 XML dumps。
支持断点续传。
"""

import os
import sys
import argparse
import urllib.request

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings

WIKI_DUMP_URL = "https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2"


def download_with_progress(url: str, save_path: str):
    """下载文件，支持断点续传"""
    # 检查是否已有部分下载
    existing_size = 0
    if os.path.exists(save_path):
        existing_size = os.path.getsize(save_path)
        print(f"发现已有文件，大小: {existing_size / 1024 / 1024:.1f}MB")

    headers = {}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    req = urllib.request.Request(url, headers=headers)

    try:
        response = urllib.request.urlopen(req, timeout=300)
        total_size = int(response.headers.get("Content-Length", 0))

        if existing_size > 0 and response.status != 206:
            # 服务器不支持断点续传，重新下载
            print("服务器不支持断点续传，重新下载...")
            existing_size = 0

        mode = "ab" if existing_size > 0 else "wb"
        downloaded = existing_size

        with open(save_path, mode) as f:
            while True:
                chunk = response.read(8192)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)

                # 打印进度
                if total_size > 0:
                    progress = downloaded / total_size * 100
                    print(f"\r下载进度: {downloaded / 1024 / 1024:.1f}MB / "
                          f"{total_size / 1024 / 1024:.1f}MB ({progress:.1f}%)", end="")
                else:
                    print(f"\r已下载: {downloaded / 1024 / 1024:.1f}MB", end="")

        print(f"\n下载完成: {save_path}")

    except Exception as e:
        print(f"\n下载失败: {e}")
        print("可以重新运行此脚本继续下载（支持断点续传）")


def extract_with_wikiextractor(bz2_path: str, output_dir: str):
    """使用WikiExtractor解析XML"""
    try:
        from wikiextractor import WikiExtractor
        print(f"正在使用WikiExtractor解析: {bz2_path}")
        WikiExtractor.main([
            "--output", output_dir,
            "--processes", "4",
            "--no-templates",
            "--filter_disambig_pages",
            bz2_path,
        ])
        print(f"解析完成: {output_dir}")
    except ImportError:
        print("WikiExtractor未安装，请安装: pip install wikiextractor")
        print("或手动运行: python -m wikiextractor --output <dir> <bz2_file>")
    except Exception as e:
        print(f"解析失败: {e}")
        print("请尝试手动运行: python -m wikiextractor --output <dir> <bz2_file>")


def main():
    parser = argparse.ArgumentParser(description="下载Wikipedia中文数据")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="原始数据保存目录",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="跳过下载步骤",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="跳过解析步骤",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=WIKI_DUMP_URL,
        help="Wiki dump下载地址",
    )

    args = parser.parse_args()

    raw_dir = args.output_dir or settings.RAW_DIR
    os.makedirs(raw_dir, exist_ok=True)

    bz2_path = os.path.join(raw_dir, "zhwiki-latest-pages-articles.xml.bz2")
    extract_dir = os.path.join(raw_dir, "extracted")

    # 1. 下载数据
    if not args.skip_download:
        if os.path.exists(bz2_path):
            print(f"数据文件已存在: {bz2_path}")
        else:
            print(f"开始下载Wikipedia中文数据...")
            print(f"URL: {args.url}")
            download_with_progress(args.url, bz2_path)
    else:
        print("跳过下载步骤")

    # 2. 解析数据
    if not args.skip_extract:
        if os.path.exists(extract_dir) and os.listdir(extract_dir):
            print(f"已存在解析结果: {extract_dir}")
        else:
            if os.path.exists(bz2_path):
                extract_with_wikiextractor(bz2_path, extract_dir)
            else:
                print(f"未找到数据文件: {bz2_path}")
                print("请先下载数据或使用 --skip-extract 跳过")
    else:
        print("跳过解析步骤")

    print("\n完成！可以运行以下命令导入数据:")
    print("  python scripts/import_data.py")


if __name__ == "__main__":
    main()
