// Image encoding with llama.cpp's mtmd and the model's mmproj, so that Citri
// can place image embeddings in a prompt. The text model given to mtmd is the
// vocabulary-only model that Citri::Vocab already holds.
#include "bindings.h"
#undef DEPRECATED
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"

#include <string.h>

#ifdef CITRI_HAS_WEBP
#include <webp/decode.h>

static bool is_webp_buf(const unsigned char *buf, size_t len) {
    return len >= 12 && memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8, "WEBP", 4) == 0;
}

static mtmd_bitmap *decode_webp_bitmap(const unsigned char *buf, size_t len) {
    int nx = 0, ny = 0;
    uint8_t *rgb = WebPDecodeRGB(buf, len, &nx, &ny);
    if (!rgb) return NULL;
    mtmd_bitmap *bitmap = (nx > 0 && ny > 0) ? mtmd_bitmap_init((uint32_t)nx, (uint32_t)ny, rgb) : NULL;
    WebPFree(rgb);
    return bitmap;
}
#endif

static VALUE vision_class;

struct vision {
    mtmd_context *ctx;
    long width; // floats per embedding row: the text model's input width
};

static void free_vision(void *ptr) {
    struct vision *v = ptr;
    if (v->ctx) mtmd_free(v->ctx);
    xfree(ptr);
}

static const rb_data_type_t vision_type = {
    "Citri::Vision", {NULL, free_vision}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static struct vision *vision(VALUE value) {
    struct vision *v;
    TypedData_Get_Struct(value, struct vision, &vision_type, v);
    if (!v->ctx) rb_raise(rb_eIOError, "vision encoder is closed");
    return v;
}

static void free_bitmap(struct mtmd_helper_bitmap_wrapper *w) {
    if (w->bitmap) mtmd_bitmap_free(w->bitmap);
    if (w->video_ctx) mtmd_helper_video_free(w->video_ctx);
}

// gpu: nil for the CPU, or the PCI address of the GPU to encode on (ggml's
// device_id), which must be one of ggml's devices.
static VALUE vision_open(VALUE self, VALUE path, VALUE vocab, VALUE width, VALUE threads, VALUE gpu) {
    struct mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = !NIL_P(gpu);
    if (params.use_gpu) {
        const char *address = StringValueCStr(gpu);
        for (size_t i = 0; i < ggml_backend_dev_count() && !params.device; ++i) {
            ggml_backend_dev_t device = ggml_backend_dev_get(i);
            struct ggml_backend_dev_props props;
            ggml_backend_dev_get_props(device, &props);
            if (props.type == GGML_BACKEND_DEVICE_TYPE_GPU && props.device_id && !strcmp(props.device_id, address))
                params.device = device;
        }
        if (!params.device) rb_raise(rb_eArgError, "ggml has no GPU at %s", address);
    }
    params.use_mmap = true;
    params.n_threads = NUM2INT(threads);
    params.print_timings = false;
    params.warmup = false;
    struct vision *v;
    VALUE result = TypedData_Make_Struct(vision_class, struct vision, &vision_type, v);
    const struct llama_model *model = citri_vocab_model(vocab);
    // a vocabulary-only model does not know its width, so the caller gives it
    v->width = NUM2LONG(width);
    v->ctx = mtmd_init_from_file(StringValueCStr(path), model, params);
    if (!v->ctx) rb_raise(rb_eIOError, "could not open the vision encoder");
    if (!mtmd_support_vision(v->ctx)) rb_raise(rb_eArgError, "the mmproj has no vision encoder");
    return result;
}

static VALUE vision_close(VALUE self, VALUE value) {
    struct vision *v;
    TypedData_Get_Struct(value, struct vision, &vision_type, v);
    if (v->ctx) mtmd_free(v->ctx);
    v->ctx = NULL;
    return Qnil;
}

// The image chunk of one image: decoded, resized and split into tokens by
// mtmd's preprocessing, which does not run the encoder.
struct image_chunk {
    struct mtmd_helper_bitmap_wrapper bitmap;
    mtmd_input_chunks *chunks;
    const mtmd_input_chunk *image;
};

static void free_chunk(struct image_chunk *c) {
    if (c->chunks) mtmd_input_chunks_free(c->chunks);
    free_bitmap(&c->bitmap);
}

static void tokenize_image(mtmd_context *ctx, VALUE bytes, struct image_chunk *c) {
    StringValue(bytes);
    const unsigned char *buf = (const unsigned char *)RSTRING_PTR(bytes);
    size_t len = (size_t)RSTRING_LEN(bytes);
    c->bitmap.bitmap = NULL;
    c->bitmap.video_ctx = NULL;
#ifdef CITRI_HAS_WEBP
    if (is_webp_buf(buf, len)) c->bitmap.bitmap = decode_webp_bitmap(buf, len);
#endif
    if (!c->bitmap.bitmap) {
        struct mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
        c->bitmap = mtmd_helper_bitmap_init_from_buf(ctx, buf, len, false, opt);
    }
    c->chunks = NULL;
    c->image = NULL;
    if (!c->bitmap.bitmap) rb_raise(rb_eArgError, "could not decode the image");
    const mtmd_bitmap *bitmaps[] = {c->bitmap.bitmap};
    mtmd_input_text text = {mtmd_default_marker(), strlen(mtmd_default_marker()), false, true};
    c->chunks = mtmd_input_chunks_init();
    int32_t status = mtmd_tokenize(ctx, c->chunks, &text, bitmaps, 1);
    for (size_t i = 0; status == 0 && i < mtmd_input_chunks_size(c->chunks); ++i) {
        const mtmd_input_chunk *chunk = mtmd_input_chunks_get(c->chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) c->image = chunk;
    }
    if (!c->image) {
        free_chunk(c);
        rb_raise(rb_eArgError, "could not tokenize the image");
    }
}

// [positions, n_pos]: uint32 (t, y, x) per token relative to the image's first
// position, and the positions the image advances.
static VALUE chunk_positions(const mtmd_input_chunk *image) {
    size_t n = mtmd_input_chunk_get_n_tokens(image);
    const mtmd_image_tokens *tokens = mtmd_input_chunk_get_tokens_image(image);
    VALUE positions = rb_str_new(NULL, (long)(n * 3 * sizeof(uint32_t)));
    uint32_t *pos = (uint32_t *)RSTRING_PTR(positions);
    for (size_t i = 0; i < n; ++i) {
        struct mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(tokens, 0, i);
        pos[i * 3] = p.t;
        pos[i * 3 + 1] = p.y;
        pos[i * 3 + 2] = p.x;
    }
    return rb_ary_new_from_args(2, positions, INT2NUM(mtmd_input_chunk_get_n_pos(image)));
}

// Returns [positions, n_pos] (see chunk_positions) without encoding.
static VALUE vision_tokenize(VALUE self, VALUE value, VALUE bytes) {
    struct image_chunk c;
    tokenize_image(vision(value)->ctx, bytes, &c);
    VALUE result = chunk_positions(c.image);
    free_chunk(&c);
    return result;
}

// Returns [embeddings, positions, n_pos]: float32 rows of the model's input
// width, one per image token, then as tokenize.
static VALUE vision_encode(VALUE self, VALUE value, VALUE bytes) {
    struct vision *v = vision(value);
    struct image_chunk c;
    tokenize_image(v->ctx, bytes, &c);
    if (mtmd_encode_chunk(v->ctx, c.image) != 0) {
        free_chunk(&c);
        rb_raise(rb_eRuntimeError, "could not encode the image");
    }
    size_t n = mtmd_input_chunk_get_n_tokens(c.image);
    VALUE embeddings = rb_str_new((const char *)mtmd_get_output_embd(v->ctx), (long)(n * v->width * sizeof(float)));
    VALUE rest = chunk_positions(c.image);
    free_chunk(&c);
    return rb_ary_new_from_args(3, embeddings, rb_ary_entry(rest, 0), rb_ary_entry(rest, 1));
}

void citri_init_vision(VALUE citri) {
    vision_class = rb_define_class_under(citri, "Vision", rb_cObject);
    rb_undef_alloc_func(vision_class);
    rb_define_singleton_method(vision_class, "native_open", vision_open, 5);
    rb_define_singleton_method(vision_class, "close", vision_close, 1);
    rb_define_singleton_method(vision_class, "encode", vision_encode, 2);
    rb_define_singleton_method(vision_class, "tokenize", vision_tokenize, 2);
}
