#include "private_words.glsl"
#include "kv_words.glsl"

// A 256-channel Q8 head stores 64 words of codes followed by eight FP16 scales.
const uint Q8_HEAD_WORDS = 68u;
const uint Q8_SCALE_OFFSET = 64u;

float cache_scale(uint head,uint block) {
    return unpackHalf2x16(KV_READ[head+Q8_SCALE_OFFSET+block/2])[block%2];
}

float cache_value(uint head,uint channel) {
    int packed=int(KV_READ[head+channel/4]);
    return cache_scale(head,channel/32)*float(bitfieldExtract(packed,int(channel%4)*8,8));
}
