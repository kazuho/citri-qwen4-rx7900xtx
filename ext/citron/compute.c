#include "bindings.h"
#include "compute.h"

typedef struct Context {
    Compute *gpu;
    struct Context *parent;
    unsigned references;
} Context;

/* The underlying Vulkan device outlives each graph that borrows it, even
 * when Ruby collects several unreachable handles in the same GC pass. */
static void release_context(Context *ctx) {
    if (ctx && --ctx->references == 0) {
        citron_free(ctx->gpu);
        release_context(ctx->parent);
        xfree(ctx);
    }
}

static void free_handle(void *ptr) {
    Context **handle = ptr;
    release_context(*handle);
    xfree(handle);
}

static const rb_data_type_t context_type = {
    "Citron::Compute::Context", {NULL, free_handle}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};
static VALUE context_class;
static ID mapping_id;

static Context **handle(VALUE value) {
    Context **ptr;
    TypedData_Get_Struct(value, Context *, &context_type, ptr);
    return ptr;
}

static Context *context(VALUE value) {
    Context *ctx = *handle(value);
    if (!ctx) rb_raise(rb_eIOError, "Vulkan context is closed");
    return ctx;
}

static Compute *gpu(VALUE value) { return context(value)->gpu; }

static VALUE create(int argc, VALUE *argv, VALUE self) {
    VALUE bytes, shader, parent, profile, table, shared, workspace, gpu_index, staging;
    rb_scan_args(argc, argv, "72", &bytes, &shader, &parent, &profile, &table, &shared, &workspace, &gpu_index, &staging);
    int index = NIL_P(gpu_index) ? -1 : NUM2INT(gpu_index);
    if (!NIL_P(gpu_index) && index < 0) rb_raise(rb_eArgError, "GPU index must be nonnegative");
    Context *ancestor = NIL_P(parent) ? NULL : context(parent);
    Check_Type(shader, T_STRING);
    Context **slot;
    VALUE result = TypedData_Make_Struct(context_class, Context *, &context_type, slot);
    Context *ctx = *slot = ZALLOC(Context);
    ctx->references = 1;
    char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128];
    int status = citron_create(&ctx->gpu, NUM2UINT(bytes), (const void *)RSTRING_PTR(shader),
                           RSTRING_LEN(shader), ancestor ? ancestor->gpu : NULL, index, device_error, NUM2INT(profile),
                           NUM2UINT(table), NUM2UINT(shared), NUM2UINT(workspace), RTEST(staging));
    if (*device_error) rb_raise(rb_eArgError, "%s", device_error);
    if (status) rb_raise(rb_eRuntimeError, "Vulkan returned %d", status);
    ctx->parent = ancestor;
    if (ancestor) ++ancestor->references;
    return result;
}

static void invalidate_mapping(VALUE ctx) {
    VALUE mapping = rb_ivar_get(ctx, mapping_id);
    if (!NIL_P(mapping)) {
        citron_buffer_close(mapping);
        rb_ivar_set(ctx, mapping_id, Qnil);
    }
}

static VALUE close_context(VALUE self, VALUE ctx) {
    invalidate_mapping(ctx);
    Context **ptr = handle(ctx);
    release_context(*ptr);
    *ptr = NULL;
    return Qnil;
}

static VALUE mapped(VALUE self, VALUE ctx) {
    Compute *c = gpu(ctx);
    VALUE result = rb_ivar_get(ctx, mapping_id);
    if (NIL_P(result)) {
        result = citron_buffer(citron_mapped(c), citron_mapped_bytes(c), ctx, 0);
        rb_ivar_set(ctx, mapping_id, result);
    }
    return result;
}

static VALUE compact(VALUE self, VALUE ctx, VALUE ranges, VALUE count) {
    uint32_t n = NUM2UINT(count);
    const uint64_t *spans = citron_buffer_input(ranges, 2 * sizeof(uint64_t) * n);
    invalidate_mapping(ctx);
    return INT2NUM(citron_compact_staging(gpu(ctx), spans, n));
}

static VALUE transfer(VALUE self, VALUE ctx, VALUE offset, VALUE bytes) {
    Compute *c = gpu(ctx);
    uint32_t n = NUM2UINT(bytes);
    void *p = citron_transfer_address(c, NUM2ULL(offset), n);
    if (!p) rb_raise(rb_eRangeError, "access outside host transfer ranges");
    return citron_buffer_slice(mapped(self, ctx), (char *)p - (char *)citron_mapped(c), n);
}

static void chain(VALUE array, Compute **out, unsigned n) {
    for (unsigned i = 0; i < n; ++i) out[i] = gpu(rb_ary_entry(array, i));
}

static unsigned chain_count(VALUE array, VALUE count) {
    Check_Type(array, T_ARRAY);
    unsigned n = NUM2UINT(count);
    if (n > RARRAY_LEN(array)) rb_raise(rb_eRangeError, "chain exceeds context count");
    return n;
}

static VALUE run_chain(VALUE self, VALUE array, VALUE count, VALUE mode) {
    unsigned n = chain_count(array, count);
    VALUE storage;
    Compute **items = RB_ALLOCV_N(Compute *, storage, n);
    chain(array, items, n);
    int status = citron_run_chain(items, n, NUM2INT(mode));
    RB_ALLOCV_END(storage);
    return INT2NUM(status);
}

static VALUE run_target(VALUE self, VALUE array, VALUE count, VALUE head, VALUE mode, VALUE restore, VALUE checkpoint) {
    unsigned n = chain_count(array, count);
    VALUE storage;
    Compute **items = RB_ALLOCV_N(Compute *, storage, n);
    chain(array, items, n);
    int status = citron_run_target(items, n, NUM2INT(head), NUM2UINT(mode), NUM2INT(restore), NUM2INT(checkpoint));
    RB_ALLOCV_END(storage);
    return INT2NUM(status);
}

static VALUE r_workspace_masks(VALUE self, VALUE ctx, VALUE private_mask, VALUE shared_mask) {
    citron_workspace_masks(gpu(ctx), NUM2UINT(private_mask), NUM2UINT(shared_mask));
    return Qnil;
}

static VALUE r_device_name(VALUE self, VALUE ctx) {
    return rb_str_new_cstr(citron_device_name(gpu(ctx)));
}

static VALUE r_host_table_offset(VALUE self, VALUE ctx) {
    return UINT2NUM(citron_host_table_offset(gpu(ctx)));
}

static VALUE r_upload_region(VALUE self, VALUE ctx, VALUE owner, VALUE offset) {
    return INT2NUM(citron_upload_region(gpu(ctx), gpu(owner), NUM2UINT(offset)));
}

static VALUE r_upload(VALUE self, VALUE ctx) {
    return INT2NUM(citron_upload(gpu(ctx)));
}

static VALUE r_kv_buffer(VALUE self, VALUE ctx, VALUE bytes, VALUE stage) {
    return INT2NUM(citron_kv_buffer(gpu(ctx), NUM2UINT(bytes), NUM2UINT(stage)));
}

static VALUE r_finish(VALUE self, VALUE ctx) {
    return INT2NUM(citron_finish(gpu(ctx)));
}

static VALUE r_run(VALUE self, VALUE ctx) {
    return INT2NUM(citron_run(gpu(ctx)));
}

static VALUE r_begin_prompt(VALUE self, VALUE ctx) {
    return INT2NUM(citron_begin_prompt(gpu(ctx)));
}

static VALUE r_begin_extra(VALUE self, VALUE ctx, VALUE mode) {
    return INT2NUM(citron_begin_extra(gpu(ctx), NUM2UINT(mode)));
}

static VALUE r_run_draft(VALUE self, VALUE ctx, VALUE mode) {
    return INT2NUM(citron_run_draft(gpu(ctx), NUM2UINT(mode)));
}

static VALUE r_input(VALUE self, VALUE ctx, VALUE offset, VALUE bytes) {
    citron_input(gpu(ctx), NUM2ULL(offset), NUM2UINT(bytes));
    return Qnil;
}

// Compute.inputs(ctx, [[offset, bytes], ...]): one upload with one barrier.
static VALUE r_inputs(VALUE self, VALUE ctx, VALUE ranges) {
    Check_Type(ranges, T_ARRAY);
    long n = RARRAY_LEN(ranges);
    if (n > 16) rb_raise(rb_eArgError, "at most 16 input ranges");
    uint64_t offsets[16];
    uint32_t bytes[16];
    for (long i = 0; i < n; ++i) {
        VALUE r = rb_ary_entry(ranges, i);
        Check_Type(r, T_ARRAY);
        offsets[i] = NUM2ULL(rb_ary_entry(r, 0));
        bytes[i] = NUM2UINT(rb_ary_entry(r, 1));
    }
    citron_inputs(gpu(ctx), offsets, bytes, (unsigned)n);
    return Qnil;
}

static VALUE r_output(VALUE self, VALUE ctx, VALUE offset, VALUE bytes) {
    citron_output(gpu(ctx), NUM2ULL(offset), NUM2UINT(bytes));
    return Qnil;
}

static VALUE r_bind_shared_buffer(VALUE self, VALUE dst, VALUE binding, VALUE src) {
    return INT2NUM(citron_bind_shared_buffer(gpu(dst), NUM2UINT(binding), gpu(src)));
}

static VALUE r_link(VALUE self, VALUE dst, VALUE src, VALUE input, VALUE output, VALUE bytes) {
    citron_link(gpu(dst), gpu(src), NUM2ULL(input), NUM2ULL(output), NUM2UINT(bytes));
    return Qnil;
}

static VALUE r_add_kernel(VALUE self, VALUE ctx, VALUE shader, VALUE length) {
    return INT2NUM(citron_add_kernel(gpu(ctx), citron_buffer_input(shader, NUM2SIZET(length)), NUM2SIZET(length)));
}

static VALUE r_add_matrix_kernel(VALUE self, VALUE ctx, VALUE shader, VALUE length, VALUE wave) {
    return INT2NUM(citron_add_matrix_kernel(gpu(ctx), citron_buffer_input(shader, NUM2SIZET(length)), NUM2SIZET(length), NUM2INT(wave)));
}

static VALUE r_add_variant(VALUE self, VALUE ctx, VALUE shader, VALUE length, VALUE count, VALUE values) {
    return INT2NUM(citron_add_variant(gpu(ctx),
        citron_buffer_input(shader, NUM2SIZET(length)),
        NUM2SIZET(length),
        NUM2UINT(count),
        NUM2UINT(count) ? citron_buffer_input(values, sizeof(uint32_t) * NUM2UINT(count)) : NULL));
}

static VALUE r_add_wave32_variant(VALUE self, VALUE ctx, VALUE shader, VALUE length, VALUE count, VALUE values) {
    return INT2NUM(citron_add_wave32_variant(gpu(ctx),
        citron_buffer_input(shader, NUM2SIZET(length)),
        NUM2SIZET(length),
        NUM2UINT(count),
        NUM2UINT(count) ? citron_buffer_input(values, sizeof(uint32_t) * NUM2UINT(count)) : NULL));
}

static VALUE r_dispatch(VALUE self, VALUE ctx, VALUE params, VALUE groups) {
    citron_dispatch(gpu(ctx), citron_buffer_input(params, 16), NUM2UINT(groups));
    return Qnil;
}

static VALUE r_record(VALUE self, VALUE ctx, VALUE kernel, VALUE params, VALUE groups) {
    citron_record(gpu(ctx), NUM2UINT(kernel), citron_buffer_input(params, 64), NUM2UINT(groups));
    return Qnil;
}

static VALUE r_record_grid(VALUE self, VALUE ctx, VALUE kernel, VALUE params, VALUE groups, VALUE batch, VALUE depth) {
    citron_record_grid(gpu(ctx),
        NUM2UINT(kernel),
        citron_buffer_input(params, 64),
        NUM2UINT(groups),
        NUM2UINT(batch),
        NUM2UINT(depth));
    return Qnil;
}

static VALUE r_record_grid_unjoined(VALUE self, VALUE ctx, VALUE kernel, VALUE params, VALUE groups, VALUE batch, VALUE depth) {
    citron_record_grid_unjoined(gpu(ctx),
        NUM2UINT(kernel),
        citron_buffer_input(params, 64),
        NUM2UINT(groups),
        NUM2UINT(batch),
        NUM2UINT(depth));
    return Qnil;
}

static VALUE r_last_times(VALUE self, VALUE ctx, VALUE times, VALUE capacity) {
    return INT2NUM(citron_last_times(gpu(ctx), citron_buffer_output(times, sizeof(double) * NUM2UINT(capacity)), NUM2UINT(capacity)));
}

static VALUE r_last_ticks(VALUE self, VALUE ctx, VALUE ticks, VALUE capacity) {
    return INT2NUM(citron_last_ticks(gpu(ctx), citron_buffer_output(ticks, 2 * sizeof(double) * NUM2UINT(capacity)), NUM2UINT(capacity)));
}

// An upload may restore a shorter common prefix from a parked session.
// Stream each layer through the same bounded staging range for RAM and file caches.
static VALUE r_transfer_kv(VALUE self, VALUE ctx, VALUE offset, VALUE scratch, VALUE chunk, VALUE bytes,
                           VALUE data, VALUE position, VALUE restore) {
    Compute *c = gpu(ctx);
    uint32_t start = NUM2UINT(offset), host = NUM2UINT(scratch), step = NUM2UINT(chunk), len = NUM2UINT(bytes);
    int upload = RTEST(restore), fd = -1;
    int64_t pos = 0;
    if (!NIL_P(position)) {
        fd = NUM2INT(data);
        pos = NUM2LL(position);
        if (fd < 0 || pos < 0 || pos > INT64_MAX - len) rb_raise(rb_eRangeError, "invalid KV file range");
    } else if (upload) {
        Check_Type(data, T_STRING);
        if (RSTRING_LEN(data) < len) rb_raise(rb_eArgError, "KV checkpoint is shorter than the prefix");
    } else {
        data = rb_str_new(NULL, len);
    }
    char *mapped = citron_transfer_address(c, host, step);
    if (!mapped || !step || start > UINT32_MAX - len) rb_raise(rb_eRangeError, "invalid KV transfer range");
    for (uint32_t i = 0; i < len;) {
        uint32_t n = len - i < step ? len - i : step;
        if (upload) {
            if (fd >= 0) citron_transfer_file(fd, pos+i, mapped, n, 1);
            else memcpy(mapped, RSTRING_PTR(data)+i, n);
        }
        int status = citron_transfer_kv(c, start+i, host, n, upload);
        if (status) rb_raise(rb_eRuntimeError, "KV checkpoint transfer failed (%d)", status);
        if (!upload) {
            if (fd >= 0) citron_transfer_file(fd, pos+i, mapped, n, 0);
            else memcpy(RSTRING_PTR(data)+i, mapped, n);
        }
        i += n;
    }
    return data;
}

// A host K/V cache is mapped, so RAM and file caches copy it directly.
static VALUE r_transfer_host_kv(VALUE self, VALUE ctx, VALUE offset, VALUE bytes, VALUE data,
                                VALUE position, VALUE restore) {
    uint32_t len = NUM2UINT(bytes);
    int upload = RTEST(restore), fd = -1;
    int64_t pos = 0;
    if (!NIL_P(position)) {
        fd = NUM2INT(data);
        pos = NUM2LL(position);
        if (fd < 0 || pos < 0 || pos > INT64_MAX - len) rb_raise(rb_eRangeError, "invalid KV file range");
    } else if (upload) {
        Check_Type(data, T_STRING);
        if (RSTRING_LEN(data) < len) rb_raise(rb_eArgError, "KV checkpoint is shorter than the prefix");
    } else {
        data = rb_str_new(NULL, len);
    }
    char *mapped = citron_host_kv_address(gpu(ctx), NUM2UINT(offset), len);
    if (!mapped) rb_raise(rb_eRuntimeError, "host KV checkpoint transfer failed");
    if (fd >= 0) citron_transfer_file(fd, pos, mapped, len, upload);
    else if (upload) memcpy(mapped, RSTRING_PTR(data), len);
    else memcpy(RSTRING_PTR(data), mapped, len);
    return data;
}

// [device-local heap budget, VRAM other processes use] in bytes.
static VALUE r_device_memory(VALUE self, VALUE gpu_index) {
    uint64_t budget, used;
    char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128];
    int status = citron_device_memory(NIL_P(gpu_index) ? -1 : NUM2INT(gpu_index), &budget, &used, device_error);
    if (*device_error) rb_raise(rb_eArgError, "%s", device_error);
    if (status) rb_raise(rb_eRuntimeError, "Vulkan returned %d", status);
    return rb_ary_new_from_args(2, ULL2NUM(budget), ULL2NUM(used));
}

static VALUE r_local_copies(VALUE self, VALUE ctx, VALUE copies, VALUE count) {
    citron_local_copies(gpu(ctx), citron_buffer_input(copies, sizeof(VkBufferCopy) * NUM2UINT(count)), NUM2UINT(count));
    return Qnil;
}

void citron_init_compute(VALUE citron) {
    VALUE mod = rb_define_module_under(citron, "Compute");
    context_class = rb_define_class_under(mod, "Context", rb_cObject);
    rb_undef_alloc_func(context_class);
    mapping_id = rb_intern("@mapped_buffer");
    rb_define_singleton_method(mod, "create", create, -1);
    rb_define_singleton_method(mod, "free", close_context, 1);
    rb_define_singleton_method(mod, "mapped", mapped, 1);
    rb_define_singleton_method(mod, "compact_staging", compact, 3);
    rb_define_singleton_method(mod, "transfer_address", transfer, 3);
    rb_define_singleton_method(mod, "run_chain", run_chain, 3);
    rb_define_singleton_method(mod, "run_target", run_target, 6);
    rb_define_singleton_method(mod, "workspace_masks", r_workspace_masks, 3);
    rb_define_singleton_method(mod, "device_name", r_device_name, 1);
    rb_define_singleton_method(mod, "host_table_offset", r_host_table_offset, 1);
    rb_define_singleton_method(mod, "upload_region", r_upload_region, 3);
    rb_define_singleton_method(mod, "upload", r_upload, 1);
    rb_define_singleton_method(mod, "kv_buffer", r_kv_buffer, 3);
    rb_define_singleton_method(mod, "finish", r_finish, 1);
    rb_define_singleton_method(mod, "run", r_run, 1);
    rb_define_singleton_method(mod, "begin_prompt", r_begin_prompt, 1);
    rb_define_singleton_method(mod, "begin_extra", r_begin_extra, 2);
    rb_define_singleton_method(mod, "run_draft", r_run_draft, 2);
    rb_define_singleton_method(mod, "input", r_input, 3);
    rb_define_singleton_method(mod, "inputs", r_inputs, 2);
    rb_define_singleton_method(mod, "output", r_output, 3);
    rb_define_singleton_method(mod, "bind_shared_buffer", r_bind_shared_buffer, 3);
    rb_define_singleton_method(mod, "link", r_link, 5);
    rb_define_singleton_method(mod, "add_kernel", r_add_kernel, 3);
    rb_define_singleton_method(mod, "add_matrix_kernel", r_add_matrix_kernel, 4);
    rb_define_singleton_method(mod, "add_variant", r_add_variant, 5);
    rb_define_singleton_method(mod, "add_wave32_variant", r_add_wave32_variant, 5);
    rb_define_singleton_method(mod, "dispatch", r_dispatch, 3);
    rb_define_singleton_method(mod, "record", r_record, 4);
    rb_define_singleton_method(mod, "record_grid", r_record_grid, 6);
    rb_define_singleton_method(mod, "record_grid_unjoined", r_record_grid_unjoined, 6);
    rb_define_singleton_method(mod, "last_times", r_last_times, 3);
    rb_define_singleton_method(mod, "last_ticks", r_last_ticks, 3);
    rb_define_singleton_method(mod, "transfer_kv", r_transfer_kv, 8);
    rb_define_singleton_method(mod, "transfer_host_kv", r_transfer_host_kv, 6);
    rb_define_singleton_method(mod, "device_memory", r_device_memory, 1);
    rb_define_singleton_method(mod, "local_copies", r_local_copies, 3);
}
