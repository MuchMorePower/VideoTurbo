import os
import re
import torch

def visualize_sparse_bsr(row_ptr, col_idx, block_size, grid_size=(20, 20)):
    """
    可视化 Block Sparse Row (BSR) 稀疏矩阵结构（仅结构，不含数值）。
    
    参数:
        row_ptr (Tensor): 长度为 (num_block_rows + 1), int32/int64
        col_idx (Tensor): 长度为 (num_blocks,), 每个是 block 的列索引
        block_size (tuple): (row_block_size, col_block_size)
        grid_size (tuple): (max_rows, max_cols) 压缩显示的字符图尺寸
    返回:
        str: 可打印的字符图，表示稀疏结构
    """
    if not isinstance(row_ptr, torch.Tensor):
        row_ptr = torch.tensor(row_ptr)
    if not isinstance(col_idx, torch.Tensor):
        col_idx = torch.tensor(col_idx)

    row_block_size, col_block_size = block_size
    num_block_rows = row_ptr.shape[0] - 1
    num_blocks = col_idx.shape[0]

    # Estimate the total size of the dense matrix
    num_rows = num_block_rows * row_block_size
    max_block_col = col_idx.max().item() if col_idx.numel() > 0 else 0
    num_cols = (max_block_col + 1) * col_block_size

    # Construct dense structure mask
    dense = torch.zeros((num_rows, num_cols), dtype=torch.float32)
    for block_row in range(num_block_rows):
        start = row_ptr[block_row].item()
        end = row_ptr[block_row + 1].item()
        for i in range(start, end):
            block_col = col_idx[i].item()
            r_start = block_row * row_block_size
            r_end = r_start + row_block_size
            c_start = block_col * col_block_size
            c_end = c_start + col_block_size
            dense[r_start:r_end, c_start:c_end] = 1.0

    # Compress to character map
    dense = dense.numpy()
    total_rows, total_cols = dense.shape
    max_rows, max_cols = grid_size

    def cdiv(a, b):
        return (a + (b - 1)) // b

    row_step = max(1, cdiv(total_rows, max_rows))
    col_step = max(1, cdiv(total_cols, max_cols))

    def summarize_block(patch):
        mean = patch.mean()
        if mean == 1:
            return "█" * 2
        elif mean == 0:
            return "  "
        else:
            return "░" * 2

    vis = ""
    for r in range(0, total_rows, row_step):
        for c in range(0, total_cols, col_step):
            patch = dense[r:r+row_step, c:c+col_step]
            vis += summarize_block(patch)
        vis += "\n"

    return vis


def get_unique_filename(path):
    """
    如果文件不存在，原样返回。
    如果文件存在且形如 '7-0.jsonl'，则自动递增为 '7-1.jsonl', '7-2.jsonl'。
    如果是不带数字的普通文件名，则降级加后缀，如 'log_1.jsonl'。
    """
    if not os.path.exists(path):
        return path
    
    dirname, filename = os.path.split(path)
    base, ext = os.path.splitext(filename)
    
    # 正则匹配以“-[数字]”结尾的文件名，例如 "7-0"
    match = re.search(r'^(.*)-(\d+)$', base)
    if match:
        prefix = match.group(1)
        counter = int(match.group(2)) + 1
        while True:
            new_filename = f"{prefix}-{counter}{ext}"
            new_path = os.path.join(dirname, new_filename)
            if not os.path.exists(new_path):
                return new_path
            counter += 1
    else:
        # 如果没有类似的连字符数字，使用通用的下划线递增规则
        counter = 1
        while True:
            new_filename = f"{base}_{counter}{ext}"
            new_path = os.path.join(dirname, new_filename)
            if not os.path.exists(new_path):
                return new_path
            counter += 1

