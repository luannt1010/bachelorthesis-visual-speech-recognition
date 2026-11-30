import time 
import torch 
from contextlib import contextmanager

@contextmanager
def profile_phase(device="cpu"):
    """
    torch.cuda.synchronize: đợi gpu được truyền vào xong task
    torch.cuda.max_memory_allocated: đọc số byte bộ nhớ tensor lớn nhất mà torch đã cấp phát kể từ lần reset
    torch.cuda.reset_peak_memory_stats: bắt đầu theo dõi lại đỉnh bộ nhớ khi gọi nó
    """
    device = torch.device(device)
    is_cuda = device.type == "cuda"
    stats = {"elapsed_sec": 0.0, "peak_vram_mb": None}
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    try:
        yield stats
    finally:
        if is_cuda:
            torch.cuda.synchronize(device)
        end = time.perf_counter()
        stats["elapsed_sec"] = end - start 
        if is_cuda:
            peak_bytes = torch.cuda.max_memory_allocated(device)
            stats["peak_vram_mb"] = peak_bytes / 1024**2

# with profile_phase(device="cpu") as stats:
#     result = sum(range(100_000))

# print(stats["elapsed_sec"])
# print(stats["peak_vram_mb"])  # None khi chạy CPU