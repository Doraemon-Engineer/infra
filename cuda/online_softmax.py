import torch
import triton
import triton.language as tl


@triton.jit
def _online_softmax_kernel(X, Y, n_cols, stride_row, stride_col,
                           BLOCK_SIZE: tl.constexpr):
    # 每个 program 处理一行，按列分块。
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_row
    y_row = Y + row * n_cols
    offsets = tl.arange(0, BLOCK_SIZE)

    # 第一遍：同时维护已读元素的最大值 m 和分母 d = sum(exp(x - m))。
    m = -float("inf")
    d = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        x = tl.load(x_row + cols * stride_col, mask=cols < n_cols,
                    other=-float("inf")).to(tl.float32)
        new_m = tl.maximum(m, tl.max(x, axis=0))
        # 前几个块可能全是 -inf，避免计算 -inf - (-inf)。
        base = tl.where(new_m == -float("inf"), 0.0, new_m)
        # 最大值变化时，把旧分母换算到新的基准，再加上当前块的贡献。
        d = d * tl.exp(m - base) + tl.sum(tl.exp(x - base), axis=0)
        m = new_m

    # 第二遍：用整行最终的 m 和 d 归一化，不需要缓存整行。
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < n_cols
        x = tl.load(x_row + cols * stride_col, mask=mask,
                    other=-float("inf")).to(tl.float32)
        tl.store(y_row + cols, tl.exp(x - m) / d, mask=mask)


def online_softmax(x: torch.Tensor) -> torch.Tensor:
    """对二维 CUDA 张量按行做 softmax，仅实现前向计算。"""
    if x.ndim != 2 or not x.is_cuda:
        raise ValueError("输入必须是二维 CUDA 张量")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("仅支持 float16、bfloat16 和 float32")

    n_rows, n_cols = x.shape
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.numel() == 0:
        return y

    block_size = min(1024, triton.next_power_of_2(n_cols))
    with torch.cuda.device(x.device):
        _online_softmax_kernel[(n_rows,)](
            x, y, n_cols, x.stride(0), x.stride(1), BLOCK_SIZE=block_size
        )
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for width in (1, 127, 1024, 1025, 8193):
            x = torch.randn((32, width), device="cuda", dtype=dtype)
            if width > 1024:
                x[0, :1024] = -torch.inf
                x[1, -1] = 1000
            actual = online_softmax(x)
            expected = torch.softmax(x, dim=1)
            torch.testing.assert_close(actual, expected)
            error = (actual - expected).abs().max().item()
            print(f"{dtype}  width={width:5d}  max_error={error:.3e}")
