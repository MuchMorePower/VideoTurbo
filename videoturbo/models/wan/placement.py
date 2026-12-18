import torch
import triton
import triton.language as tl


def wan_token_reorder_to_token_major(
    tensor, fix_len, reorder_len, reorder_num_frame, frame_size
):
    """Reorder it from frame major to token major!"""
    assert reorder_len == reorder_num_frame * frame_size
    assert tensor.shape[2] == fix_len + reorder_len

    tensor[:, :, :-fix_len, :] = (
        tensor[:, :, :-fix_len:, :]
        .reshape(
            tensor.shape[0],
            tensor.shape[1],
            reorder_num_frame,
            frame_size,
            tensor.shape[3],
        )
        .transpose(2, 3)
        .reshape(tensor.shape[0], tensor.shape[1], reorder_len, tensor.shape[3])
    )
    return tensor


def wan_token_reorder_to_frame_major(
    tensor, fix_len, reorder_len, reorder_num_frame, frame_size
):
    """Reorder it from token major to frame major!"""
    assert reorder_len == reorder_num_frame * frame_size
    assert tensor.shape[2] == fix_len + reorder_len

    tensor[:, :, :-fix_len:, :] = (
        tensor[:, :, :-fix_len:, :]
        .reshape(
            tensor.shape[0],
            tensor.shape[1],
            frame_size,
            reorder_num_frame,
            tensor.shape[3],
        )
        .transpose(2, 3)
        .reshape(tensor.shape[0], tensor.shape[1], reorder_len, tensor.shape[3])
    )
    return tensor


@triton.jit
def wan_sparse_head_placement_kernel(
    query_ptr,
    key_ptr,
    value_ptr,  # [cfg, num_heads, seq_len, head_dim] seq_len = context_length + num_frame * frame_size
    query_out_ptr,
    key_out_ptr,
    value_out_ptr,  # [cfg, num_heads, seq_len, head_dim]
    best_mask_idx_ptr,  # [cfg, num_heads]
    query_stride_b,
    query_stride_h,
    query_stride_s,
    query_stride_d,
    mask_idx_stride_b,
    mask_idx_stride_h,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    context_length: tl.constexpr,
    num_frame: tl.constexpr,
    frame_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Copy query, key, value to output
    # range: [b, h, block_id * block_size: block_id * block_size + block_size, :]
    cfg = tl.program_id(0)
    head = tl.program_id(1)
    block_id = tl.program_id(2)

    start_id = block_id * BLOCK_SIZE
    end_id = start_id + BLOCK_SIZE
    end_id = tl.where(end_id > seq_len, seq_len, end_id)

    # Load best mask idx (0 is spatial, 1 is temporal)
    is_temporal = tl.load(
        best_mask_idx_ptr + cfg * mask_idx_stride_b + head * mask_idx_stride_h
    )

    offset_token = tl.arange(0, BLOCK_SIZE) + start_id
    offset_mask = offset_token < seq_len
    offset_d = tl.arange(0, head_dim)

    if is_temporal:
        frame_id = offset_token // frame_size
        patch_id = offset_token - frame_id * frame_size
        offset_store_token = tl.where(
            offset_token >= seq_len - context_length,
            offset_token,
            patch_id * num_frame + frame_id,
        )

        offset_load = (
            cfg * query_stride_b
            + head * query_stride_h
            + offset_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query = query_ptr + offset_load
        offset_key = key_ptr + offset_load
        offset_value = value_ptr + offset_load

        offset_store = (
            cfg * query_stride_b
            + head * query_stride_h
            + offset_store_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query_out = query_out_ptr + offset_store
        offset_key_out = key_out_ptr + offset_store
        offset_value_out = value_out_ptr + offset_store

        # Maybe tune the pipeline here
        query = tl.load(offset_query, mask=offset_mask[:, None])
        tl.store(offset_query_out, query, mask=offset_mask[:, None])
        key = tl.load(offset_key, mask=offset_mask[:, None])
        tl.store(offset_key_out, key, mask=offset_mask[:, None])
        value = tl.load(offset_value, mask=offset_mask[:, None])
        tl.store(offset_value_out, value, mask=offset_mask[:, None])

    else:
        offset_load = (
            cfg * query_stride_b
            + head * query_stride_h
            + offset_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query = query_ptr + offset_load
        offset_key = key_ptr + offset_load
        offset_value = value_ptr + offset_load

        offset_store = offset_load
        offset_query_out = query_out_ptr + offset_store
        offset_key_out = key_out_ptr + offset_store
        offset_value_out = value_out_ptr + offset_store

        # Maybe tune the pipeline here
        query = tl.load(offset_query, mask=offset_mask[:, None])
        tl.store(offset_query_out, query, mask=offset_mask[:, None])
        key = tl.load(offset_key, mask=offset_mask[:, None])
        tl.store(offset_key_out, key, mask=offset_mask[:, None])
        value = tl.load(offset_value, mask=offset_mask[:, None])
        tl.store(offset_value_out, value, mask=offset_mask[:, None])


def wan_sparse_head_placement(
    query,
    key,
    value,
    query_out,
    key_out,
    value_out,
    best_mask_idx,
    context_length,
    num_frame,
    frame_size,
):
    cfg, num_heads, seq_len, head_dim = query.shape
    BLOCK_SIZE = 128
    assert seq_len == context_length + num_frame * frame_size

    grid = (cfg, num_heads, (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE)

    wan_sparse_head_placement_kernel[grid](
        query,
        key,
        value,
        query_out,
        key_out,
        value_out,
        best_mask_idx,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        best_mask_idx.stride(0),
        best_mask_idx.stride(1),
        seq_len,
        head_dim,
        context_length,
        num_frame,
        frame_size,
        BLOCK_SIZE,
    )


@triton.jit
def wan_sparse_lse_placement_kernel(
    lse_ptr,
    lse_out_ptr,
    best_mask_idx_ptr,
    lse_stride_b,
    lse_stride_h,
    lse_stride_s,
    lse_out_stride_b,
    lse_out_stride_h,
    lse_out_stride_s,
    mask_idx_stride_b,
    mask_idx_stride_h,
    seq_len: tl.constexpr,
    context_length: tl.constexpr,
    num_frame: tl.constexpr,
    frame_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cfg = tl.program_id(0)
    head = tl.program_id(1)
    block_id = tl.program_id(2)

    offset_token = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offset_mask = offset_token < seq_len
    is_temporal = tl.load(
        best_mask_idx_ptr + cfg * mask_idx_stride_b + head * mask_idx_stride_h
    )

    offset_load = cfg * lse_stride_b + head * lse_stride_h + offset_token * lse_stride_s

    if is_temporal:
        frame_id = offset_token // frame_size
        patch_id = offset_token - frame_id * frame_size
        offset_store_token = tl.where(
            offset_token >= seq_len - context_length,
            offset_token,
            patch_id * num_frame + frame_id,
        )
    else:
        offset_store_token = offset_token

    offset_store = (
        cfg * lse_out_stride_b
        + head * lse_out_stride_h
        + offset_store_token * lse_out_stride_s
    )
    lse_value = tl.load(lse_ptr + offset_load, mask=offset_mask)
    tl.store(lse_out_ptr + offset_store, lse_value, mask=offset_mask)


def wan_sparse_lse_placement(
    lse, lse_out, best_mask_idx, context_length, num_frame, frame_size
):
    """Apply Wan's head-wise frame-major/token-major permutation to [B, H, L] LSE."""
    cfg, num_heads, seq_len = lse.shape
    assert lse_out.shape == lse.shape
    assert best_mask_idx.shape == (cfg, num_heads)
    assert seq_len == context_length + num_frame * frame_size

    block_size = 512
    grid = (cfg, num_heads, triton.cdiv(seq_len, block_size))
    wan_sparse_lse_placement_kernel[grid](
        lse,
        lse_out,
        best_mask_idx,
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        lse_out.stride(0),
        lse_out.stride(1),
        lse_out.stride(2),
        best_mask_idx.stride(0),
        best_mask_idx.stride(1),
        seq_len,
        context_length,
        num_frame,
        frame_size,
        block_size,
    )
    return lse_out


def ref_wan_sparse_head_placement(
    query, key, value, best_mask_idx, context_length, num_frame, frame_size
):
    cfg, num_heads, seq_len, head_dim = query.shape
    assert seq_len == context_length + num_frame * frame_size

    query_out = query.clone()
    key_out = key.clone()
    value_out = value.clone()

    # Spatial
    (
        query_out[best_mask_idx == 0],
        key_out[best_mask_idx == 0],
        value_out[best_mask_idx == 0],
    ) = (
        query[best_mask_idx == 0],
        key[best_mask_idx == 0],
        value[best_mask_idx == 0],
    )

    # Temporal
    (
        query_out[best_mask_idx == 1],
        key_out[best_mask_idx == 1],
        value_out[best_mask_idx == 1],
    ) = (
        wan_token_reorder_to_token_major(
            query[best_mask_idx == 1].unsqueeze(0),
            context_length,
            num_frame * frame_size,
            num_frame,
            frame_size,
        ).squeeze(0),
        wan_token_reorder_to_token_major(
            key[best_mask_idx == 1].unsqueeze(0),
            context_length,
            num_frame * frame_size,
            num_frame,
            frame_size,
        ).squeeze(0),
        wan_token_reorder_to_token_major(
            value[best_mask_idx == 1].unsqueeze(0),
            context_length,
            num_frame * frame_size,
            num_frame,
            frame_size,
        ).squeeze(0),
    )

    return query_out, key_out, value_out


@triton.jit
def wan_hidden_states_placement_kernel(
    hidden_states_ptr,  # [cfg, num_heads, seq_len, head_dim] seq_len = context_length + num_frame * frame_size
    hidden_states_out_ptr,  # [cfg, num_heads, seq_len, head_dim]
    best_mask_idx_ptr,  # [cfg, num_heads]
    hidden_states_stride_b,
    hidden_states_stride_h,
    hidden_states_stride_s,
    hidden_states_stride_d,
    mask_idx_stride_b,
    mask_idx_stride_h,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    context_length: tl.constexpr,
    num_frame: tl.constexpr,
    frame_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Copy hidden_states to output
    # range: [b, h, block_id * block_size: block_id * block_size + block_size, :]
    cfg = tl.program_id(0)
    head = tl.program_id(1)
    block_id = tl.program_id(2)

    start_id = block_id * BLOCK_SIZE
    end_id = start_id + BLOCK_SIZE
    end_id = tl.where(end_id > seq_len, seq_len, end_id)

    # Load best mask idx (0 is spatial, 1 is temporal)
    is_temporal = tl.load(
        best_mask_idx_ptr + cfg * mask_idx_stride_b + head * mask_idx_stride_h
    )

    offset_token = tl.arange(0, BLOCK_SIZE) + start_id
    offset_mask = offset_token < seq_len
    offset_d = tl.arange(0, head_dim)

    if is_temporal:
        patch_id = offset_token // num_frame
        frame_id = offset_token - patch_id * num_frame
        offset_store_token = tl.where(
            offset_token >= seq_len - context_length,
            offset_token,
            frame_id * frame_size + patch_id,
        )

        offset_load = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states = hidden_states_ptr + offset_load

        offset_store = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_store_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states_out = hidden_states_out_ptr + offset_store

        # Maybe tune the pipeline here
        hidden_states = tl.load(offset_hidden_states, mask=offset_mask[:, None])
        tl.store(offset_hidden_states_out, hidden_states, mask=offset_mask[:, None])
    else:
        offset_load = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states = hidden_states_ptr + offset_load

        offset_store = offset_load
        offset_hidden_states_out = hidden_states_out_ptr + offset_store

        # Maybe tune the pipeline here
        hidden_states = tl.load(offset_hidden_states, mask=offset_mask[:, None])
        tl.store(offset_hidden_states_out, hidden_states, mask=offset_mask[:, None])


def wan_hidden_states_placement(
    hidden_states,
    hidden_states_out,
    best_mask_idx,
    context_length,
    num_frame,
    frame_size,
):
    cfg, num_heads, seq_len, head_dim = hidden_states.shape
    BLOCK_SIZE = 128
    assert seq_len == context_length + num_frame * frame_size

    grid = (cfg, num_heads, (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE)

    wan_hidden_states_placement_kernel[grid](
        hidden_states,
        hidden_states_out,
        best_mask_idx,
        hidden_states.stride(0),
        hidden_states.stride(1),
        hidden_states.stride(2),
        hidden_states.stride(3),
        best_mask_idx.stride(0),
        best_mask_idx.stride(1),
        seq_len,
        head_dim,
        context_length,
        num_frame,
        frame_size,
        BLOCK_SIZE,
    )

    return hidden_states_out


def ref_wan_hidden_states_placement(
    hidden_states,
    output_hidden_states,
    best_mask_idx,
    context_length,
    num_frame,
    frame_size,
):
    cfg, num_heads, seq_len, head_dim = hidden_states.shape
    assert seq_len == context_length + num_frame * frame_size

    # Spatial
    output_hidden_states[best_mask_idx == 0] = hidden_states[best_mask_idx == 0]
    # Temporal
    output_hidden_states[best_mask_idx == 1] = wan_token_reorder_to_frame_major(
        hidden_states[best_mask_idx == 1].unsqueeze(0),
        context_length,
        num_frame * frame_size,
        num_frame,
        frame_size,
    ).squeeze(0)


@triton.jit
def wan_anchor_sparse_head_placement_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    query_out_ptr,
    key_out_ptr,
    value_out_ptr,
    best_mask_idx_ptr,
    query_stride_b,
    query_stride_h,
    query_stride_s,
    query_stride_d,
    mask_idx_stride_b,
    mask_idx_stride_h,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    context_length: tl.constexpr,
    num_frame: tl.constexpr,
    frame_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cfg = tl.program_id(0)
    head = tl.program_id(1)
    block_id = tl.program_id(2)

    # define start id and end id, eg.[384 ~ 512]
    start_id = block_id * BLOCK_SIZE
    end_id = start_id + BLOCK_SIZE
    end_id = tl.where(end_id > seq_len, seq_len, end_id)

    is_temporal = tl.load(
        best_mask_idx_ptr + cfg * mask_idx_stride_b + head * mask_idx_stride_h
    )
    # generate each token's index, eg.[384, 385, ..., 512]
    offset_token = tl.arange(0, BLOCK_SIZE) + start_id
    offset_mask = offset_token < seq_len
    offset_d = tl.arange(0, head_dim)

    if is_temporal:
        frame_id = offset_token // frame_size  # which frame
        patch_id = offset_token - frame_id * frame_size  # the position in their frame

        reordered_video_token = tl.where(
            frame_id == 0,
            offset_token,
            frame_size
            + patch_id * (num_frame - 1)
            + (frame_id - 1),  # calculate the new index for reordered token
        )

        offset_store_token = tl.where(
            offset_token >= seq_len - context_length,
            offset_token,
            reordered_video_token,
        )

        offset_load = (
            cfg * query_stride_b
            + head * query_stride_h
            + offset_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query = query_ptr + offset_load
        offset_key = key_ptr + offset_load
        offset_value = value_ptr + offset_load

        offset_store = (
            cfg * query_stride_b
            + head * query_stride_h
            + offset_store_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query_out = query_out_ptr + offset_store
        offset_key_out = key_out_ptr + offset_store
        offset_value_out = value_out_ptr + offset_store

        query = tl.load(offset_query, mask=offset_mask[:, None])
        tl.store(offset_query_out, query, mask=offset_mask[:, None])
        key = tl.load(offset_key, mask=offset_mask[:, None])
        tl.store(offset_key_out, key, mask=offset_mask[:, None])
        value = tl.load(offset_value, mask=offset_mask[:, None])
        tl.store(offset_value_out, value, mask=offset_mask[:, None])

    else:
        offset_load = (
            cfg * query_stride_b
            + head * query_stride_h
            + offset_token[:, None] * query_stride_s
        ) + offset_d[None, :] * query_stride_d
        offset_query = query_ptr + offset_load
        offset_key = key_ptr + offset_load
        offset_value = value_ptr + offset_load

        offset_store = offset_load
        offset_query_out = query_out_ptr + offset_store
        offset_key_out = key_out_ptr + offset_store
        offset_value_out = value_out_ptr + offset_store

        query = tl.load(offset_query, mask=offset_mask[:, None])
        tl.store(offset_query_out, query, mask=offset_mask[:, None])
        key = tl.load(offset_key, mask=offset_mask[:, None])
        tl.store(offset_key_out, key, mask=offset_mask[:, None])
        value = tl.load(offset_value, mask=offset_mask[:, None])
        tl.store(offset_value_out, value, mask=offset_mask[:, None])


def wan_anchor_sparse_head_placement(
    query,
    key,
    value,
    query_out,
    key_out,
    value_out,
    best_mask_idx,
    context_length,
    num_frame,
    frame_size,
):
    cfg, num_heads, seq_len, head_dim = query.shape
    BLOCK_SIZE = 128

    assert num_frame >= 2
    assert seq_len == context_length + num_frame * frame_size

    grid = (cfg, num_heads, triton.cdiv(seq_len, BLOCK_SIZE))

    wan_anchor_sparse_head_placement_kernel[grid](
        query,
        key,
        value,
        query_out,
        key_out,
        value_out,
        best_mask_idx,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        best_mask_idx.stride(0),
        best_mask_idx.stride(1),
        seq_len,
        head_dim,
        context_length,
        num_frame,
        frame_size,
        BLOCK_SIZE,
    )


@triton.jit
def wan_anchor_hidden_states_placement_kernel(
    hidden_states_ptr,
    hidden_states_out_ptr,
    best_mask_idx_ptr,
    hidden_states_stride_b,
    hidden_states_stride_h,
    hidden_states_stride_s,
    hidden_states_stride_d,
    mask_idx_stride_b,
    mask_idx_stride_h,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    context_length: tl.constexpr,
    num_frame: tl.constexpr,
    frame_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cfg = tl.program_id(0)
    head = tl.program_id(1)
    block_id = tl.program_id(2)

    start_id = block_id * BLOCK_SIZE
    end_id = start_id + BLOCK_SIZE
    end_id = tl.where(end_id > seq_len, seq_len, end_id)

    # Load best mask idx (0 is spatial, 1 is temporal)
    is_temporal = tl.load(
        best_mask_idx_ptr + cfg * mask_idx_stride_b + head * mask_idx_stride_h
    )

    offset_token = tl.arange(0, BLOCK_SIZE) + start_id
    offset_mask = offset_token < seq_len
    offset_d = tl.arange(0, head_dim)

    if is_temporal:
        # Inverse of anchor-preserved temporal reorder:
        # reordered layout:
        # [F0 all patches][p0:F1,F2,...][p1:F1,F2,...]...
        shifted_token = offset_token - frame_size

        patch_id = shifted_token // (num_frame - 1)
        frame_offset = shifted_token - patch_id * (num_frame - 1)
        frame_id = frame_offset + 1

        restored_video_token = tl.where(
            offset_token < frame_size,
            offset_token,
            frame_id * frame_size + patch_id,
        )

        # Keep context/text tokens unchanged if context_length > 0.
        offset_store_token = tl.where(
            offset_token >= seq_len - context_length,
            offset_token,
            restored_video_token,
        )

        offset_load = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states = hidden_states_ptr + offset_load

        offset_store = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_store_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states_out = hidden_states_out_ptr + offset_store

        hidden_states = tl.load(offset_hidden_states, mask=offset_mask[:, None])
        tl.store(offset_hidden_states_out, hidden_states, mask=offset_mask[:, None])

    else:
        offset_load = (
            cfg * hidden_states_stride_b
            + head * hidden_states_stride_h
            + offset_token[:, None] * hidden_states_stride_s
        ) + offset_d[None, :] * hidden_states_stride_d
        offset_hidden_states = hidden_states_ptr + offset_load

        offset_store = offset_load
        offset_hidden_states_out = hidden_states_out_ptr + offset_store

        hidden_states = tl.load(offset_hidden_states, mask=offset_mask[:, None])
        tl.store(offset_hidden_states_out, hidden_states, mask=offset_mask[:, None])


def wan_anchor_hidden_states_placement(
    hidden_states,
    hidden_states_out,
    best_mask_idx,
    context_length,
    num_frame,
    frame_size,
):
    cfg, num_heads, seq_len, head_dim = hidden_states.shape
    BLOCK_SIZE = 128

    assert num_frame >= 2
    assert seq_len == context_length + num_frame * frame_size

    grid = (cfg, num_heads, (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE)

    wan_anchor_hidden_states_placement_kernel[grid](
        hidden_states,
        hidden_states_out,
        best_mask_idx,
        hidden_states.stride(0),
        hidden_states.stride(1),
        hidden_states.stride(2),
        hidden_states.stride(3),
        best_mask_idx.stride(0),
        best_mask_idx.stride(1),
        seq_len,
        head_dim,
        context_length,
        num_frame,
        frame_size,
        BLOCK_SIZE,
    )

    return hidden_states_out
