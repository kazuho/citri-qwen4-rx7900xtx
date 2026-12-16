#ifndef KV_WORDS_GLSL
#define KV_WORDS_GLSL
// The Q8 K/V cache. Binding 8 is the arena itself, or a buffer in system
// memory when the layer group keeps its K/V cache on the host. Binding 9 is
// the cache as prefill attention reads it: the arena, or a VRAM copy that
// kv_stage_copy refills from the host cache before each layer's attention.
#ifdef KV_WRITABLE
layout(binding=8,std430) buffer KvWords { uint kv_words[]; };
layout(binding=9,std430) buffer KvStage { uint kv_stage[]; };
#else
layout(binding=8,std430) readonly buffer KvWords { uint kv_words[]; };
layout(binding=9,std430) readonly buffer KvStage { uint kv_stage[]; };
#endif
#ifdef KV_STAGE_READ
#define KV_READ kv_stage
#else
#define KV_READ kv_words
#endif
#endif
