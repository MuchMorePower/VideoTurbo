from ..forward_binding import bind_method
from typing import Any, Dict, Optional, Tuple, Union

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_hunyuan_video import (
    HunyuanVideoSingleTransformerBlock,
    HunyuanVideoTransformer3DModel,
    HunyuanVideoTransformerBlock,
)
from diffusers.utils import USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers

from ...logger import logger
from ...operator_kernel.backend import get_backend, load_kernel
from ...operator_kernel.forward_gate_residual import gate_residual
from ...operator_kernel.forward_layernorm import (
    hunyuan_gate_layernorm_modulate,
    hunyuan_layernorm_modulate,
)
from ...timer import time_logging_decorator
from ..gsrs_hilbert import enter_hilbert, hilbert_forward_scope, leave_hilbert


def _double_stream_adaln(ada_norm, hidden_states, temb):
    parameters = ada_norm.linear(ada_norm.silu(temb))
    shift, scale, gate, shift_mlp, scale_mlp, gate_mlp = parameters.chunk(6, dim=1)
    hidden_states = hunyuan_layernorm_modulate(
        ada_norm.norm, hidden_states, scale, shift
    )
    return hidden_states, gate, shift_mlp, scale_mlp, gate_mlp


class HunyuanVideoSingleTransformerBlock_Sparse(HunyuanVideoSingleTransformerBlock):
    """Single Stream Transformer Block"""

    @time_logging_decorator("Level 0 Hunyuan Single Block - forward")
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        timestep: Optional[int] = None,
        step_index: Optional[int] = None,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_seq_length = encoder_hidden_states.shape[1]
        hidden_states = torch.cat([hidden_states, encoder_hidden_states], dim=1)

        residual = hidden_states

        # 1. Input normalization
        with time_logging_decorator("Level 1 Single - norm & modulate"):
            parameters = self.norm.linear(self.norm.silu(temb))
            shift, scale, gate = parameters.chunk(3, dim=1)
            norm_hidden_states = hunyuan_layernorm_modulate(
                self.norm.norm, hidden_states, scale, shift
            )

        backend = get_backend()
        pack_proj_input = None
        if (
            backend != "pytorch"
            and norm_hidden_states.is_cuda
            and not torch.is_grad_enabled()
            and self.attn.pre_only
            and getattr(self.attn.processor, "supports_head_output", False)
            and type(self.act_mlp) is torch.nn.GELU
            and self.act_mlp.approximate == "tanh"
        ):
            pack_proj_input = load_kernel(
                backend, "hunyuan_proj_input", "pack_proj_input"
            )

        with time_logging_decorator("Level 1 Single - proj_act_mlp"):
            mlp_hidden_states = self.proj_mlp(norm_hidden_states)
            if pack_proj_input is None:
                mlp_hidden_states = self.act_mlp(mlp_hidden_states)

        norm_hidden_states, norm_encoder_hidden_states = (
            norm_hidden_states[:, :-text_seq_length, :],
            norm_hidden_states[:, -text_seq_length:, :],
        )

        # 2. Attention
        output_kwargs = (
            {"return_head_output": True} if pack_proj_input is not None else {}
        )
        with time_logging_decorator("Level 1 Single - attn"):
            attn_output, context_attn_output = self.attn(
                hidden_states=norm_hidden_states,
                encoder_hidden_states=norm_encoder_hidden_states,
                attention_mask=attention_mask,
                image_rotary_emb=image_rotary_emb,
                timestep=timestep,
                step_index=step_index,
                **output_kwargs,
            )
            if pack_proj_input is None:
                attn_output = torch.cat((attn_output, context_attn_output), dim=1)

        # 3. Modulation and residual connection
        with time_logging_decorator("Level 1 Single - Concat and Linear"):
            if pack_proj_input is None:
                hidden_states = torch.cat((attn_output, mlp_hidden_states), dim=2)
            else:
                try:
                    hidden_states = pack_proj_input(attn_output, mlp_hidden_states)
                except ValueError:
                    attn_output = attn_output.transpose(1, 2).flatten(2, 3)
                    mlp_hidden_states = self.act_mlp(mlp_hidden_states)
                    hidden_states = torch.cat((attn_output, mlp_hidden_states), dim=2)
            del attn_output, context_attn_output, mlp_hidden_states
            hidden_states = self.proj_out(hidden_states)

        with time_logging_decorator("Level 1 Single - gate & add"):
            hidden_states = gate_residual(residual, hidden_states, gate)

            hidden_states, encoder_hidden_states = (
                hidden_states[:, :-text_seq_length, :],
                hidden_states[:, -text_seq_length:, :],
            )
        return hidden_states, encoder_hidden_states


class HunyuanVideoTransformerBlock_Sparse(HunyuanVideoTransformerBlock):
    """Double Stream Transformer Block"""

    @time_logging_decorator("Level 0 Hunyuan Double Block - forward")
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        timestep: Optional[int] = None,
        step_index: Optional[int] = None,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Input normalization
        with time_logging_decorator("Level 1 Double - norm & modulate 1"):
            (norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp) = (
                _double_stream_adaln(self.norm1, hidden_states, temb)
            )
            (
                norm_encoder_hidden_states,
                c_gate_msa,
                c_shift_mlp,
                c_scale_mlp,
                c_gate_mlp,
            ) = _double_stream_adaln(self.norm1_context, encoder_hidden_states, temb)

        # 2. Joint attention
        with time_logging_decorator("Level 1 Double - attn"):
            attn_output, context_attn_output = self.attn(
                hidden_states=norm_hidden_states,
                encoder_hidden_states=norm_encoder_hidden_states,
                attention_mask=attention_mask,
                image_rotary_emb=freqs_cis,
                timestep=timestep,
                step_index=step_index,
            )

        # 3. Modulation and residual connection
        with time_logging_decorator("Level 1 Double - gate, norm & modulate"):
            hidden_states, norm_hidden_states = hunyuan_gate_layernorm_modulate(
                self.norm2, hidden_states, attn_output, gate_msa, scale_mlp, shift_mlp
            )
            encoder_hidden_states, norm_encoder_hidden_states = (
                hunyuan_gate_layernorm_modulate(
                    self.norm2_context,
                    encoder_hidden_states,
                    context_attn_output,
                    c_gate_msa,
                    c_scale_mlp,
                    c_shift_mlp,
                )
            )

        # 4. Feed-forward
        with time_logging_decorator("Level 1 Double - ffn"):
            ff_output = self.ff(norm_hidden_states)
            context_ff_output = self.ff_context(norm_encoder_hidden_states)

        with time_logging_decorator("Level 1 Double - gate & add 2"):
            hidden_states = gate_residual(hidden_states, ff_output, gate_mlp)
            encoder_hidden_states = gate_residual(
                encoder_hidden_states, context_ff_output, c_gate_mlp
            )

        return hidden_states, encoder_hidden_states


class HunyuanVideoTransformer3DModel_Sparse(HunyuanVideoTransformer3DModel):
    """Hunyuan Video Transformer 3D Model"""

    # step_index = -1
    # last_timestep = -1.0

    @hilbert_forward_scope
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        pooled_projections: torch.Tensor,
        guidance: torch.Tensor = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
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
        p, p_t = self.config.patch_size, self.config.patch_size_t
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p
        post_patch_width = width // p
        first_frame_num_tokens = 1 * post_patch_height * post_patch_width

        if not hasattr(self, "last_timestep"):
            self.last_timestep = 2000
        if not hasattr(self, "step_index"):
            self.step_index = -1

        # current_ts = timestep[0].item() if torch.is_tensor(timestep) else timestep
        # print(f"current_ts:{current_ts}, last_timestep:{self.last_timestep}")
        # if current_ts > self.last_timestep:
        #     self.step_index = 0 # 重置去噪步
        #     # self.last_timestep = -1
        # elif current_ts < self.last_timestep:
        #     self.step_index += 1
        #     self.last_timestep = current_ts

        if hasattr(self, "scheduler"):
            self.step_index = self.scheduler.step_index
        else:
            self.step_index = 0
        self.step_index = 0 if self.step_index is None else self.step_index
        # print(f"Current Step: {self.step_index}")

        # 1. RoPE
        image_rotary_emb = self.rope(hidden_states)

        # 2. Conditional embeddings
        temb, token_replace_emb = self.time_text_embed(
            timestep, pooled_projections, guidance
        )

        hidden_states = self.x_embedder(hidden_states)
        if (
            hidden_states.is_cuda
            and get_backend() != "pytorch"
            and not (torch.is_grad_enabled() and hidden_states.requires_grad)
        ):
            # Reuse token-major storage across the first norm and residual update.
            hidden_states = hidden_states.contiguous()
        encoder_hidden_states = self.context_embedder(
            encoder_hidden_states, timestep, encoder_attention_mask
        )

        if (
            getattr(self, "_gsrs_hilbert_enabled", False)
            and token_replace_emb is not None
        ):
            raise ValueError(
                "Hilbert Hunyuan token replacement/I2V conditioning is unsupported"
            )
        hidden_states, image_rotary_emb, hilbert_inverse = enter_hilbert(
            self,
            hidden_states,
            image_rotary_emb,
            (post_patch_num_frames, post_patch_height, post_patch_width),
        )

        # 3. Attention mask preparation
        latent_sequence_length = hidden_states.shape[1]
        condition_sequence_length = encoder_hidden_states.shape[1]
        sequence_length = latent_sequence_length + condition_sequence_length
        attention_mask = torch.ones(
            batch_size, sequence_length, device=hidden_states.device, dtype=torch.bool
        )  # [B, N]
        effective_condition_sequence_length = encoder_attention_mask.sum(
            dim=1, dtype=torch.int
        )  # [B,]
        effective_sequence_length = (
            latent_sequence_length + effective_condition_sequence_length
        )
        indices = torch.arange(sequence_length, device=hidden_states.device).unsqueeze(
            0
        )  # [1, N]
        mask_indices = indices >= effective_sequence_length.unsqueeze(1)  # [B, N]
        attention_mask = attention_mask.masked_fill(mask_indices, False)
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, N]

        # 4. Transformer blocks
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for block in self.transformer_blocks:
                hidden_states, encoder_hidden_states = (
                    self._gradient_checkpointing_func(
                        block,
                        hidden_states,
                        encoder_hidden_states,
                        temb,
                        attention_mask,
                        image_rotary_emb,
                        token_replace_emb,
                        first_frame_num_tokens,
                    )
                )

            for block in self.single_transformer_blocks:
                hidden_states, encoder_hidden_states = (
                    self._gradient_checkpointing_func(
                        block,
                        hidden_states,
                        encoder_hidden_states,
                        temb,
                        attention_mask,
                        image_rotary_emb,
                        token_replace_emb,
                        first_frame_num_tokens,
                    )
                )

        else:
            for block in self.transformer_blocks:
                hidden_states, encoder_hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    attention_mask,
                    image_rotary_emb,
                    timestep,
                    self.step_index,
                    token_replace_emb,
                    first_frame_num_tokens,
                )

            for block in self.single_transformer_blocks:
                hidden_states, encoder_hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    attention_mask,
                    image_rotary_emb,
                    timestep,
                    self.step_index,
                    token_replace_emb,
                    first_frame_num_tokens,
                )

        hidden_states = leave_hilbert(hidden_states, hilbert_inverse)

        # 5. Output projection
        parameters = self.norm_out.linear(
            self.norm_out.silu(temb).to(hidden_states.dtype)
        )
        scale, shift = parameters.chunk(2, dim=1)
        hidden_states = hunyuan_layernorm_modulate(
            self.norm_out.norm, hidden_states, scale, shift
        )
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size,
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            -1,
            p_t,
            p,
            p,
        )
        hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7)
        hidden_states = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (hidden_states,)

        return Transformer2DModelOutput(sample=hidden_states)


def replace_sparse_forward(pipe, *, enabled=True):
    transformer = pipe.transformer
    if (
        getattr(getattr(transformer, "config", None), "image_condition_type", None)
        == "token_replace"
    ):
        # Token replacement uses a different block signature and gate layout.
        # Optimize Q/K preparation inside DenseProcessor only.
        return
    bind_method(transformer, HunyuanVideoTransformer3DModel_Sparse.forward, enabled)
    # Keep the distinct I2V token-replacement gates in their native blocks.
    for block in transformer.transformer_blocks:
        if isinstance(block, HunyuanVideoTransformerBlock):
            bind_method(block, HunyuanVideoTransformerBlock_Sparse.forward, enabled)
    for block in transformer.single_transformer_blocks:
        if isinstance(block, HunyuanVideoSingleTransformerBlock):
            bind_method(
                block, HunyuanVideoSingleTransformerBlock_Sparse.forward, enabled
            )
