#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CIFAR-10 并行分块下载器（支持断点续传 + md5 校验）。

为什么不直接用 torchvision 的 download=True
------------------------------------------------
1. torchvision 自带的 _urlretrieve 以 "wb" 打开文件，**不支持断点续传**，
   连接一断就从 0% 重新开始（这正是浏览器停在 75% 后前功尽弃的原因）。
2. 官方源 cs.toronto.edu 在国内极慢。
3. 单连接会被限速，所以这里把文件切成 N 块、开 N 个线程并发拉取，
   每块独立落盘、独立续传，断掉任何一块都不影响其它块。

用法（在项目根目录执行）
------------------------------------------------
    python scripts/download_cifar10.py                 # 默认 bcebos 源, 16 线程
    python scripts/download_cifar10.py --workers 32    # 网络差就加线程
    python scripts/download_cifar10.py --source toronto
    python scripts/download_cifar10.py --list          # 查看所有源

脚本结束后 data/ 下会有 torchvision 期望的目录结构：
    data/cifar-10-python.tar.gz      170 MB（可删）
    data/cifar-10-batches-py/        解压后的 5 个 train batch + test batch
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

FILENAME = "cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"      # torchvision CIFAR10.tgz_md5
EXTRACT_DIR = "cifar-10-batches-py"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

SOURCES: dict[str, str] = {
    # 百度 BOS，PaddlePaddle 官方数据集镜像；经探测是同一个文件（字节数一致）
    "bcebos": "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz",
    "toronto": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "toronto-http": "http://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
}


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def md5_of(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def head(url: str, timeout: int = 25) -> tuple[int, bool]:
    """返回 (文件字节数, 是否支持 Range)。"""
    req = urllib.request.Request(url, headers={"User-Agent": UA}, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        size = int(r.headers.get("Content-Length", 0))
        ranges = (r.headers.get("Accept-Ranges", "") or "").lower() == "bytes"
        return size, ranges


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


# --------------------------------------------------------------------------- #
# 分块下载
# --------------------------------------------------------------------------- #
def fetch_chunk(
    url: str,
    start: int,
    end: int,
    part_path: str,
    progress: list[int],
    lock: threading.Lock,
    stop: threading.Event,
    retries: int = 30,
) -> None:
    """下载 [start, end] 闭区间到 part_path，已存在的部分自动续传。"""
    expected = end - start + 1
    delay = 1.0

    for attempt in range(retries):
        if stop.is_set():
            return
        have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        if have > expected:                      # 越界说明上次写坏了，重来
            os.remove(part_path)
            with lock:
                progress[0] -= have
            have = 0
        if have == expected:
            return

        headers = {"User-Agent": UA, "Range": f"bytes={start + have}-{end}"}
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp, open(part_path, "ab") as f:
                if resp.status != 206 and have > 0:
                    # 服务器忽略了 Range，清空本块从头写，避免拼接出错
                    # （Windows 上不能删除已打开的文件，所以用 truncate）
                    f.seek(0)
                    f.truncate()
                    with lock:
                        progress[0] -= have
                    continue
                while not stop.is_set():
                    buf = resp.read(1 << 16)
                    if not buf:
                        break
                    f.write(buf)
                    with lock:
                        progress[0] += len(buf)
            delay = 1.0
        except Exception:                        # 网络抖动：退避后重试
            if stop.is_set():
                return
            time.sleep(delay)
            delay = min(delay * 1.5, 15.0)

    have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    if have != expected:
        raise RuntimeError(
            f"分块 [{start}-{end}] 下载失败：{human(have)} / {human(expected)}"
        )


def progress_printer(progress: list[int], total: int, lock: threading.Lock, stop: threading.Event) -> None:
    t0 = time.time()
    last_bytes, last_t = 0, t0
    while not stop.is_set():
        time.sleep(2)
        with lock:
            done = progress[0]
        now = time.time()
        speed = (done - last_bytes) / max(now - last_t, 1e-6)
        last_bytes, last_t = done, now
        pct = done / total * 100 if total else 0
        eta = (total - done) / speed if speed > 1 else float("inf")
        bar = "#" * int(pct / 4)
        print(
            f"\r[{bar:<25}] {pct:5.1f}%  {human(done)}/{human(total)}  "
            f"{human(speed)}/s  ETA {eta/60:4.1f}min   ",
            end="",
            flush=True,
        )


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="并行下载 CIFAR-10（断点续传 + md5 校验）")
    ap.add_argument("--root", default="data", help="数据存放目录，默认 data")
    ap.add_argument("--source", default="bcebos", choices=sorted(SOURCES), help="下载源")
    ap.add_argument("--workers", type=int, default=16, help="并发线程数，默认 16")
    ap.add_argument("--list", action="store_true", help="列出所有源后退出")
    args = ap.parse_args()

    if args.list:
        for k, v in SOURCES.items():
            print(f"{k:14s} {v}")
        return 0

    os.makedirs(args.root, exist_ok=True)
    final_path = os.path.join(args.root, FILENAME)
    extract_path = os.path.join(args.root, EXTRACT_DIR)

    # 已经解压好就无需再下
    if os.path.isdir(extract_path) and os.path.exists(os.path.join(extract_path, "test_batch")):
        print(f"[skip] 数据集已就绪：{extract_path}")
        return 0

    # 已有完整 tar 包则跳过下载
    if os.path.exists(final_path):
        print(f"[check] 发现 {final_path}，校验 md5 ...")
        if md5_of(final_path) == MD5:
            print("[ok] md5 匹配，跳过下载")
            return extract(final_path, args.root)

    url = SOURCES[args.source]
    print(f"[info] 源       {args.source}  {url}")
    try:
        total, ranges = head(url)
    except Exception as exc:
        print(f"[error] 无法连接该源：{exc}\n        换一个源试试：--source toronto")
        return 2
    print(f"[info] 文件大小 {human(total)}   支持 Range: {ranges}")

    if total != 170498071:
        print("[warn] 文件大小与官方 170498071 字节不一致，md5 校验可能失败")

    if not ranges:
        print("[warn] 该源不支持 Range，无法并发/续传，退化为单线程")

    workers = max(1, min(args.workers, 64))
    n_chunks = workers if ranges else 1
    step = total // n_chunks
    bounds = []
    for i in range(n_chunks):
        s = i * step
        e = total - 1 if i == n_chunks - 1 else (i + 1) * step - 1
        bounds.append((s, e))

    part_dir = os.path.join(args.root, ".parts")
    os.makedirs(part_dir, exist_ok=True)

    progress = [0]
    lock = threading.Lock()
    stop = threading.Event()

    # 已下载的旧分块统计进进度
    for i, (s, e) in enumerate(bounds):
        p = os.path.join(part_dir, f"part{i:03d}")
        if os.path.exists(p):
            progress[0] += min(os.path.getsize(p), e - s + 1)

    printer = threading.Thread(target=progress_printer, args=(progress, total, lock, stop), daemon=True)
    printer.start()

    t0 = time.time()
    ok = True
    try:
        with ThreadPoolExecutor(max_workers=n_chunks) as pool:
            futures = [
                pool.submit(
                    fetch_chunk, url, s, e,
                    os.path.join(part_dir, f"part{i:03d}"),
                    progress, lock, stop,
                )
                for i, (s, e) in enumerate(bounds)
            ]
            for fut in as_completed(futures):
                fut.result()
    except Exception as exc:
        ok = False
        print(f"\n[error] {exc}")
    finally:
        stop.set()
        printer.join(timeout=3)
        print()

    if not ok:
        print("[hint] 已下载的分块保留在 data/.parts/，重跑本脚本会继续，不会从头开始。")
        return 3

    # 合并分块
    print("[merge] 合并分块 ...")
    tmp_final = final_path + ".tmp"
    with open(tmp_final, "wb") as out:
        for i, (s, e) in enumerate(bounds):
            with open(os.path.join(part_dir, f"part{i:03d}"), "rb") as f:
                shutil.copyfileobj(f, out, 1 << 20)
    elapsed = time.time() - t0
    print(f"[done] 下载完成，用时 {elapsed/60:.1f} 分钟，平均 {human(total/elapsed)}/s")

    # 校验
    print("[check] 校验 md5 ...")
    got = md5_of(tmp_final)
    if got != MD5:
        print(f"[error] md5 不匹配\n        期望 {MD5}\n        实际 {got}")
        print("[hint] 这个源的副本可能不完整，删掉后换个源重试：--source toronto")
        os.remove(tmp_final)
        return 4

    os.replace(tmp_final, final_path)
    shutil.rmtree(part_dir, ignore_errors=True)
    print("[ok] md5 匹配")

    return extract(final_path, args.root)


def extract(tar_path: str, root: str) -> int:
    print(f"[extract] 解压到 {root}/ ...")
    with tarfile.open(tar_path, "r:gz") as tf:
        try:
            tf.extractall(root, filter="data")   # Python 3.12+，更安全
        except TypeError:
            tf.extractall(root)
    base = os.path.join(root, EXTRACT_DIR)
    need = ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4",
            "data_batch_5", "test_batch", "batches.meta"]
    missing = [n for n in need if not os.path.exists(os.path.join(base, n))]
    if missing:
        print(f"[error] 解压后缺少文件：{missing}")
        return 5
    print(f"[ok] 完成：{base}")
    print("\n接下来可以这样用：")
    print("    from torchvision.datasets import CIFAR10")
    print(f"    ds = CIFAR10(root='{root}', train=True, download=False)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
