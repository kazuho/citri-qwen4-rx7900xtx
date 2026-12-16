.DEFAULT_GOAL := all
.PHONY: all
CFLAGS ?= -O2 -Wall -Wextra

build:
	mkdir -p $@

LLAMA_SRC = deps/llama.cpp
all: build/iq-tables.bin build/langfix.bin

build/langfix.bin: deps/qwen4-langfix/langfix_v4.pt ext/citron/langfix.rb | build
	ruby ext/citron/langfix.rb $< $@

build/iq-tables: ext/citron/iq-tables.c $(LLAMA_SRC)/ggml/src/ggml-common.h | build
	$(CC) $(CFLAGS) -I$(LLAMA_SRC)/ggml/src $< -o $@

build/iq-tables.bin: build/iq-tables
	$< > $@

all: build/attention_tile.spv

build/attention_tile.spv: shaders/attention_tile.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/tile_matvec.spv

build/tile_matvec.spv: shaders/tile_matvec.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/prepare.spv

build/prepare.spv: shaders/prepare.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/attention_tile_prompt.spv build/prepare_prompt.spv

build/%_prompt.spv: shaders/%.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DPROMPT -O $< -o $@

all: build/tile_prompt.spv build/qwen4_verify2.spv build/qwen4_verify4.spv build/qwen4_verify_partial.spv

build/qwen4_verify_partial.spv: shaders/tile_matvec.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DTOKEN_TILE=8 -DPARTIAL_WINDOW -O $< -o $@

build/qwen4_verify2.spv build/qwen4_verify4.spv: build/qwen4_verify%.spv: shaders/tile_matvec.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DTOKEN_TILE=$* -O $< -o $@

build/tile_prompt.spv: shaders/tile_matvec.comp | build
	glslc --target-env=vulkan1.3 -DTOKEN_TILE=8 -O $< -o $@

build/attention_tile.spv build/prepare.spv: shaders/token_dispatch.glsl

all: build/prompt_attention.spv

build/prompt_attention.spv: shaders/prompt_attention.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/decode_qwen4.spv

build/decode_qwen4.spv: shaders/decode.comp shaders/qwen4_ops.glsl shaders/qwen4_pool.glsl shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4 -O $< -o $@

all: build/qwen4_attention.spv

build/qwen4_attention.spv: shaders/attention_tile.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4_SPARSE -O $< -o $@

all: build/decode_qwen4_prompt.spv build/qwen4_attention_prompt.spv

build/decode_qwen4_prompt.spv: shaders/decode.comp shaders/qwen4_ops.glsl shaders/qwen4_pool.glsl shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4 -DPROMPT -O $< -o $@

build/qwen4_attention_prompt.spv: shaders/attention_tile.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4_SPARSE -DPROMPT -O $< -o $@

all: build/qwen4_expert_prompt.spv

build/qwen4_expert_prompt.spv: shaders/tile_matvec.comp | build
	glslc --target-env=vulkan1.3 -O -DEXPERT_PAIRS -DTOKEN_TILE=2 $< -o $@

all: build/dflash2.spv build/dflash2_features.spv build/dflash2_top16.spv $(foreach n,2 4 8,build/dflash2_head$(n).spv)

build/dflash2_head%.spv: shaders/tile_matvec.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DDFLASH_TARGET_HEAD -DTOKEN_TILE=$* -O $< -o $@

build/dflash2_features.spv build/dflash2_top16.spv: build/%.spv: shaders/%.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/dflash2.spv: shaders/dflash2.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_expert_tile4.spv build/qwen4_expert_tile16.spv

build/qwen4_expert_tile%.spv: shaders/tile_matvec.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DEXPERT_TILE -DTOKEN_TILE=$* $< -o $@

all: build/qwen4_mix_q8.spv build/qwen4_norm_decode.spv build/qwen4_norm_scalar.spv build/qwen4_delta_scalar.spv

build/qwen4_norm_scalar.spv build/qwen4_delta_scalar.spv: build/%.spv: shaders/%.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_mix_q8.spv: shaders/qwen4_mix_q8.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_norm_decode.spv: shaders/qwen4_norm_prepare.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O -DSTREAM_TILES=16 $< -o $@

VERIFY_FFN = qwen4_ffn_verify_input qwen4_ffn_plan qwen4_ffn_reuse_gate qwen4_ffn_verify_down
all: $(addprefix build/,$(addsuffix .spv,$(VERIFY_FFN)))
all: build/qwen4_ffn_input.spv build/qwen4_ffn_gate.spv build/qwen4_ffn_down.spv

build/qwen4_ffn_gate.spv: shaders/qwen4_gate_row.glsl shaders/qwen4_gate_select.glsl
build/qwen4_ffn_plan.spv: shaders/qwen4_gate_select.glsl
build/qwen4_ffn_verify_down.spv: shaders/qwen4_ffn_down.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DVERIFY_POSITIONS $< -o $@

build/qwen4_ffn_%.spv: shaders/qwen4_ffn_%.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/tile_matvec.spv build/tile_prompt.spv build/qwen4_expert_prompt.spv: shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl
build/decode_qwen4.spv build/decode_qwen4_prompt.spv: shaders/wave_sum64.glsl

all: build/qwen4_delta_prompt.spv build/qwen4_router_prompt.spv build/qwen4_router8_prompt.spv build/qwen4_norm_prepare.spv

build/qwen4_router8_prompt.spv: shaders/qwen4_router_prompt.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O -DROUTER_ROWS=8 $< -o $@

build/qwen4_norm_prepare.spv: shaders/qwen4_norm_prepare.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_verify_delta.spv build/qwen4_delta_commit.spv

build/qwen4_verify_delta.spv: shaders/qwen4_delta_prompt.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -DVERIFY_ROWS -O $< -o $@

build/qwen4_delta_commit.spv: shaders/qwen4_delta_prompt.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -DCOMMIT -O $< -o $@

build/qwen4_delta_prompt.spv build/qwen4_router_prompt.spv: build/%.spv: shaders/%.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_cutoff.spv

build/qwen4_cutoff.spv: shaders/qwen4_cutoff.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_projection_prompt.spv

build/qwen4_projection_prompt.spv: shaders/qwen4_projection_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

QWEN4_PREFILL_SHADERS = build/qwen4_sparse_qk.spv build/qwen4_sparse_value.spv build/qwen4_sparse_end.spv build/qwen4_scores_prompt.spv

QWEN4_PREFILL_SHADERS += build/qwen4_recurrent_pack.spv build/qwen4_mixer_down.spv build/qwen4_delta_wave.spv build/qwen4_sparse_matrix.spv build/qwen4_sparse_matrix_end.spv build/qwen4_dense_wmma.spv build/qwen4_routed_wmma.spv build/qwen4_scores_matrix.spv build/qwen4_combine_norm.spv
all: $(QWEN4_PREFILL_SHADERS)

$(QWEN4_PREFILL_SHADERS): build/%.spv: shaders/%.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_dense_wmma.spv build/qwen4_routed_wmma.spv build/qwen4_hc_wmma.spv: shaders/qwen4_matrix_half.glsl
build/qwen4_mixer_down.spv build/qwen4_dense_wmma.spv build/qwen4_scores_matrix.spv build/qwen4_scores_prompt.spv build/qwen4_combine_norm.spv: shaders/private_words.glsl
build/qwen4_scores_short.spv: shaders/qwen4_scores_prompt.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DQUERY_ROWS=8 -O $< -o $@
build/qwen4_recurrent_pack.spv: shaders/wave_sum64.glsl shaders/private_words.glsl
build/qwen4_combine_norm.spv: shaders/wave_sum64.glsl
build/qwen4_routed_wmma.spv: shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl

all: build/qwen4_cutoff_prompt.spv

build/qwen4_cutoff_prompt.spv: shaders/qwen4_cutoff.comp | build
	glslc --target-env=vulkan1.3 -O -DPROMPT $< -o $@

all: build/qwen4_iq4_matrix_prompt.spv build/qwen4_q8_matrix_prompt.spv

build/qwen4_q8_matrix_prompt.spv: shaders/qwen4_iq4_matrix_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DMATRIX_FORMAT=G_Q8 $< -o $@

build/qwen4_iq4_matrix_prompt.spv: shaders/qwen4_iq4_matrix_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_pool_prompt.spv

build/qwen4_pool_prompt.spv: shaders/qwen4_pool_prompt.comp shaders/qwen4_pool.glsl shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/qwen4_routed16_prompt.spv

build/qwen4_routed16_prompt.spv: shaders/qwen4_routed_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DTOKEN_TILE=16 $< -o $@

all: build/qwen4_projection32_prompt.spv

build/qwen4_projection32_prompt.spv: shaders/qwen4_projection_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O -DTOKEN_TILE=32 $< -o $@

all: build/qwen4_segment_prompt.spv

build/qwen4_segment_prompt.spv: shaders/qwen4_segment_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

QWEN4_PANELS = build/qwen4_panel1_prompt.spv build/qwen4_panel2_prompt.spv build/qwen4_panel4_prompt.spv

all: $(QWEN4_PANELS)

build/qwen4_panel1_prompt.spv: PANEL_FLAGS = -DBLOCKS_PER_LANE=1 -DPANEL_ROWS=2 -DPANEL_TOKENS=32
build/qwen4_panel2_prompt.spv: PANEL_FLAGS = -DBLOCKS_PER_LANE=2 -DPANEL_ROWS=4 -DPANEL_TOKENS=64
build/qwen4_panel4_prompt.spv: PANEL_FLAGS = -DBLOCKS_PER_LANE=4 -DPANEL_ROWS=2 -DPANEL_TOKENS=64
$(QWEN4_PANELS): shaders/qwen4_panel_prompt.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $(PANEL_FLAGS) $< -o $@

all: build/qwen4_half_planes_prompt.spv build/qwen4_transpose_input.spv

build/qwen4_half_planes_prompt.spv: shaders/qwen4_half_planes_prompt.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_transpose_input.spv: shaders/qwen4_transpose_input.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/decode_qwen4.spv build/decode_qwen4_prompt.spv build/qwen4_attention.spv build/qwen4_attention_prompt.spv build/qwen4_sparse_qk.spv build/qwen4_sparse_value.spv build/qwen4_sparse_matrix.spv: shaders/qwen4_kv.glsl shaders/private_words.glsl

# Wide Qwen4 graphs use a shared storage descriptor for transient word arrays.
# The head, drafter and smaller graphs use the original shaders.
build/decode_qwen4_prompt_strided.spv: shaders/decode.comp shaders/qwen4_ops.glsl shaders/qwen4_pool.glsl shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4 -DPROMPT -DSTRIDED -O $< -o $@
build/attention_tile_prompt_strided.spv: shaders/attention_tile.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DPROMPT -DSTRIDED -O $< -o $@
build/qwen4_attention_prompt_strided.spv: shaders/attention_tile.comp shaders/qwen4_kv.glsl shaders/private_words.glsl shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DQWEN4_SPARSE -DPROMPT -DSTRIDED -O $< -o $@
build/prepare_prompt_strided.spv: shaders/prepare.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DPROMPT -DSTRIDED -O $< -o $@

SELECT_STAGES = qwen4_select0 qwen4_select1 qwen4_select2 qwen4_select3 qwen4_sparse_tiles qwen4_ssm_gate_q8 qwen4_delta_input
build/qwen4_delta_input.spv: shaders/qwen4_delta_input.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@
build/qwen4_ssm_gate_q8.spv: shaders/qwen4_ssm_gate_q8.comp shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@
build/qwen4_sparse_tiles.spv: shaders/qwen4_sparse_tiles.comp shaders/qwen4_kv.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@
all: $(addprefix build/,$(addsuffix .spv,$(SELECT_STAGES)))
build/qwen4_select0.spv build/qwen4_select1.spv build/qwen4_select2.spv build/qwen4_select3.spv: build/qwen4_select%.spv: shaders/qwen4_select.comp | build
	glslc --target-env=vulkan1.3 -O -DSTAGE=$* $< -o $@

WORKSPACE_SHADERS = $(SELECT_STAGES) kv_stage_copy attention_tile attention_tile_prompt attention_tile_prompt_strided prompt_attention \
    decode_qwen4_prompt_strided qwen4_attention_prompt_strided prepare_prompt_strided decode_qwen4 qwen4_attention prepare tile_matvec decode_qwen4_prompt prepare_prompt tile_prompt \
    qwen4_norm_prepare qwen4_combine_norm qwen4_projection_prompt qwen4_panel1_prompt qwen4_panel2_prompt qwen4_panel4_prompt \
    qwen4_delta_prompt qwen4_delta_wave qwen4_router8_prompt qwen4_segment_prompt qwen4_router_prompt qwen4_transpose_input \
    qwen4_half_planes_prompt qwen4_pool_prompt qwen4_scores_prompt qwen4_scores_short qwen4_scores_matrix qwen4_cutoff_prompt qwen4_sparse_qk \
    qwen4_sparse_value qwen4_sparse_end qwen4_sparse_matrix qwen4_sparse_gated qwen4_sparse_matrix_end qwen4_mixer_down qwen4_recurrent_pack qwen4_dense_wmma qwen4_backbone_wmma qwen4_hc_wmma qwen4_small_wmma qwen4_routed_wmma $(VERIFY_FFN) qwen4_ffn_input qwen4_ffn_gate qwen4_ffn_down qwen4_norm_decode qwen4_norm_scalar qwen4_delta_scalar \
    qwen4_verify_delta qwen4_delta_commit qwen4_attention_prompt qwen4_verify_partial qwen4_verify4 qwen4_verify2 qwen4_expert_prompt qwen4_expert_tile4 qwen4_expert_tile16 \
    qwen4_mix_q8 qwen4_cutoff qwen4_iq4_matrix_prompt qwen4_q8_matrix_prompt qwen4_routed16_prompt qwen4_projection32_prompt
all: $(addprefix build/workspace/,$(addsuffix .spv,$(WORKSPACE_SHADERS)))

PROMPT_OPERANDS = qwen4_router_prompt qwen4_router8_prompt qwen4_half_planes_prompt
$(addprefix build/,$(addsuffix .spv,$(PROMPT_OPERANDS))): shaders/prompt_operands.glsl shaders/private_words.glsl

build/workspace/qwen4_router8_prompt.spv: ROUTER_FLAGS = -DROUTER_ROWS=8
build/workspace/qwen4_router8_prompt.spv build/workspace/qwen4_router_prompt.spv: shaders/qwen4_router_prompt.comp shaders/wave_sum64.glsl
build/workspace/qwen4_half_planes_prompt.spv: shaders/qwen4_half_planes_prompt.comp
$(addprefix build/workspace/,$(addsuffix .spv,$(PROMPT_OPERANDS))): shaders/prompt_operands.glsl shaders/private_words.glsl
	@mkdir -p $(@D)
	glslc --target-env=vulkan1.3 -O -DSHARED_WORKSPACE $(ROUTER_FLAGS) $(filter %.comp,$^) -o $@

build/workspace/%.spv: build/%.spv ext/citron/workspace-shader.rb
	@mkdir -p $(@D)
	ruby ext/citron/workspace-shader.rb $< $@

all: build/qwen4_sparse_gated.spv

build/qwen4_sparse_gated.spv: shaders/qwen4_sparse_matrix.comp shaders/qwen4_kv.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DFUSE_GATE -O $< -o $@

all: build/qwen4_backbone_wmma.spv

build/qwen4_backbone_wmma.spv: shaders/qwen4_dense_wmma.comp shaders/qwen4_matrix_half.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DCOMPACT_BACKBONE -O $< -o $@

all: build/qwen4_hc_wmma.spv

build/qwen4_hc_wmma.spv: shaders/qwen4_dense_wmma.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DFUSE_HC -O $< -o $@

all: build/qwen4_small_wmma.spv

build/qwen4_small_wmma.spv: shaders/qwen4_dense_wmma.comp shaders/qwen4_matrix_half.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DSMALL_TILE -O $< -o $@

all: build/qwen4_loop.spv
build/qwen4_loop.spv: shaders/qwen4_loop.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

all: build/kv_stage_copy.spv

build/kv_stage_copy.spv: shaders/kv_stage_copy.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@
