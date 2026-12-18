from ..forward_binding import bind_method
from contextlib import contextmanager
from typing import Any, Dict, Optional, Union

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_wan import (
    WanTransformer3DModel,
    WanTransformerBlock,
)
from diffusers.utils import (
    USE_PEFT_BACKEND,
    scale_lora_layers,
    unscale_lora_layers,
)

from ...logger import logger
from ...operator_kernel.forward_gate_residual import gate_residual
from ...operator_kernel.forward_layernorm import (
    wan_gate_layernorm,
    wan_layernorm_modulate,
    wan_residual_layernorm_modulate,
)
from ...operator_kernel.wan_cross_q_rmsnorm import set_wan_cross_query_rmsnorm
from ...timer import time_logging_decorator
from ..gsrs_hilbert import enter_hilbert, hilbert_forward_scope, leave_hilbert


class WanTransformerBlock_Sparse(WanTransformerBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        set_wan_cross_query_rmsnorm(self.attn2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
        timestep: int = 0,
        step_index: Optional[int] = None,
    ) -> torch.Tensor:
        if temb.ndim == 4:
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb.float()
            ).chunk(6, dim=2)
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb.float()
            ).chunk(6, dim=1)

        # 1. Self-attention
        with time_logging_decorator("Level 1 - layernorm & modulate"):
            norm_hidden_states = wan_layernorm_modulate(
                self.norm1, hidden_states, scale_msa, shift_msa
            )

        with time_logging_decorator("Level 1 - self attn"):
            attn_output = self.attn1(
                hidden_states=norm_hidden_states,
                rotary_emb=rotary_emb,
                timestep=timestep,
                step_index=step_index,
            )

        # 2. Cross-attention
        with time_logging_decorator("Level 1 - gate & add + norm2"):
            hidden_states, norm_hidden_states = wan_gate_layernorm(
                self.norm2, hidden_states, attn_output, gate_msa
            )

        with time_logging_decorator("Level 1 - cross attn"):
            attn_output = self.attn2(
                hidden_states=norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
            )

        # 3. Feed-forward
        with time_logging_decorator("Level 1 - add + norm3 & modulate"):
            hidden_states, norm_hidden_states = wan_residual_layernorm_modulate(
                self.norm3, hidden_states, attn_output, c_scale_msa, c_shift_msa
            )

        with time_logging_decorator("Level 1 - ffn"):
            ff_output = self.ffn(norm_hidden_states)
        with time_logging_decorator("Level 1 - gate & add"):
            hidden_states = gate_residual(
                hidden_states, ff_output, c_gate_msa, wan=True
            )

        return hidden_states


class WanTransformer3DModel_Sparse(WanTransformer3DModel):
    @contextmanager
    def cache_context(self, context_name: str):
        yield

    @hilbert_forward_scope
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if (
                attention_kwargs is not None
                and attention_kwargs.get("scale", None) is not None
            ):
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        rotary_emb = self.rope(hidden_states)

        if not hasattr(self, "step_index"):
            self.step_index = -1
        if hasattr(self, "scheduler"):
            self.step_index = self.scheduler.step_index
        else:
            self.step_index = 0
        self.step_index = 0 if self.step_index is None else self.step_index
        # print(f"Current Step: {self.step_index}")

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()

        embedding_timestep = attention_timestep = timestep
        timestep_seq_len = None
        if timestep.ndim == 2:
            if timestep.shape != hidden_states.shape[:2]:
                raise ValueError(
                    "per-token timestep must match the [batch, patch tokens] shape"
                )
            if getattr(self, "_gsrs_hilbert_enabled", False):
                raise ValueError(
                    "Hilbert Wan currently supports global timestep conditioning only"
                )
            timestep_seq_len = timestep.shape[1]
            embedding_timestep = timestep.flatten()
            # The I2V mask assigns zero to the conditioning frame. The sparse
            # processors use the denoising step of the frame tokens still at t.
            attention_timestep = timestep.amax(dim=1)

        (
            temb,
            timestep_proj,
            encoder_hidden_states,
            encoder_hidden_states_image,
        ) = self.condition_embedder(
            embedding_timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            timestep_seq_len=timestep_seq_len,
        )
        timestep_proj = timestep_proj.unflatten(-1, (6, -1))

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.cat(
                [encoder_hidden_states_image, encoder_hidden_states], dim=1
            )

        hidden_states, rotary_emb, hilbert_inverse = enter_hilbert(
            self,
            hidden_states,
            rotary_emb,
            (post_patch_num_frames, post_patch_height, post_patch_width),
        )

        # 4. Transformer blocks
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for block in self.blocks:
                hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    timestep_proj,
                    rotary_emb,
                    attention_timestep,
                    self.step_index,
                )
        else:
            for block in self.blocks:
                hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    timestep_proj,
                    rotary_emb,
                    timestep=attention_timestep,
                    step_index=self.step_index,
                )

        hidden_states = leave_hilbert(hidden_states, hilbert_inverse)

        # 5. Output norm, projection & unpatchify
        if temb.ndim == 3:
            shift, scale = (
                self.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)
            ).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            shift, scale = (
                self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)
            ).chunk(2, dim=1)

        # Move the shift and scale tensors to the same device as hidden_states.
        # When using multi-GPU inference via accelerate these will be on the
        # first device rather than the last device, which hidden_states ends up
        # on.
        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)

        hidden_states = wan_layernorm_modulate(
            self.norm_out, hidden_states, scale, shift
        )
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size,
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            p_t,
            p_h,
            p_w,
            -1,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)


def replace_sparse_forward(pipe, *, enabled=True):
    for name in ("transformer", "transformer_2"):
        transformer = getattr(pipe, name, None)
        if transformer is None:
            continue
        bind_method(transformer, WanTransformer3DModel_Sparse.forward, enabled)
        bind_method(transformer, WanTransformer3DModel_Sparse.cache_context, enabled)
        for block in transformer.blocks:
            bind_method(block, WanTransformerBlock_Sparse.forward, enabled)
