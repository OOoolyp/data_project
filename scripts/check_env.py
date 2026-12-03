"""环境自检：确认 torch 能不能用上 GPU。

用法
----
    python scripts/check_env.py

输出里只要看到 `CUDA available : True` 和显卡型号，就说明装对了。
如果 `CUDA available : False`，几乎都是装成了 CPU 版 torch —— 见文件末尾提示。
"""

from __future__ import annotations

import platform
import sys
import time


def main() -> int:
    import torch

    print("=" * 64)
    print("环境自检")
    print("=" * 64)
    print(f"python        : {sys.version.split()[0]}")
    print(f"platform      : {platform.platform()}")
    print(f"torch         : {torch.__version__}")
    print(f"torch CUDA 构建: {torch.version.cuda}")
    print(f"cudnn         : {torch.backends.cudnn.version()}")
    print()

    available = torch.cuda.is_available()
    print(f"CUDA available : {available}")

    if not available:
        print("\n[!] 用不上 GPU。最常见的原因：装成了 CPU-only 的 torch。")
        print("    先看 torch.__version__ 里有没有 '+cpu' 后缀；")
        print("    然后按 requirements.txt 顶部注释，用带 --index-url 的命令重装。")
        print("    另外确认容器/实例已经分配 GPU，且 nvidia-smi 能看到卡。")
        return 1

    count = torch.cuda.device_count()
    print(f"GPU count      : {count}")
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        print(
            f"  [{i}] {torch.cuda.get_device_name(i)}  "
            f"{props.total_memory / 1024**3:.1f} GB  sm{props.major}{props.minor}"
        )

    device = torch.device("cuda:0")

    # ---------------- 一次矩阵乘法，确认真的在算 ----------------
    print("\n--- 矩阵乘法基准 (4096x4096, fp16) ---")
    a = torch.randn(4096, 4096, device=device, dtype=torch.float16)
    b = torch.randn(4096, 4096, device=device, dtype=torch.float16)
    torch.cuda.synchronize()
    for _ in range(3):                       # 预热
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 10
    tflops = 2 * 4096**3 / dt / 1e12
    print(f"{dt * 1000:.2f} ms / 次  ->  {tflops:.1f} TFLOP/s")

    # ---------------- 模拟真实模型的一步训练 ----------------
    print("\n--- 本项目模型单步训练耗时 ---")
    sys.path.insert(0, ".")
    try:
        from src.models import build_model
        from src.utils import load_config

        cfg = load_config("configs/gpu.yaml")
        model = build_model(cfg).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        criterion = torch.nn.CrossEntropyLoss()
        x = torch.randn(128, 3, 32, 32, device=device)
        y = torch.randint(0, 10, (128,), device=device)

        for amp in (False, True):
            model.train()
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 10
            print(
                f"  amp={str(amp):<5}  {dt * 1000:6.1f} ms/batch  "
                f"-> 每 epoch(352 batch) 约 {dt * 352 / 60:.2f} 分钟"
            )
    except Exception as exc:                 # 缺数据或配置时不阻塞自检
        print(f"  [跳过] {type(exc).__name__}: {exc}")

    print("\n自检通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
