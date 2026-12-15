#pragma once
#include <vulkan/vulkan.h>

typedef struct Compute Compute;
void citron_free(Compute *c);
void citron_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask);
int citron_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values);
int citron_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values);
int citron_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave);
int citron_add_kernel(Compute *c, const uint32_t *code, size_t length);
int citron_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes, int host_staging);
uint32_t citron_mapped_bytes(Compute *c);
void *citron_mapped(Compute *c);
const char *citron_device_name(Compute *c);
void citron_dispatch(Compute *c, const uint32_t params[4], uint32_t groups);
void citron_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth);
void citron_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth);
void citron_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups);
int citron_upload(Compute *c);
int citron_upload_region(Compute *c, Compute *owner, uint32_t offset);
int citron_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t bytes, int upload);
int citron_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count);
uint32_t citron_host_table_offset(Compute *c);
void *citron_transfer_address(Compute *c,uint64_t offset,uint32_t bytes);
void citron_input(Compute *c, uint64_t offset, uint32_t bytes);
void citron_inputs(Compute *c, const uint64_t *offsets, const uint32_t *bytes, unsigned n);
void citron_output(Compute *c, uint64_t offset, uint32_t bytes);
int citron_finish(Compute *c);
int citron_run(Compute *c);
int citron_last_times(Compute *c, double *ms, uint32_t capacity);
int citron_last_ticks(Compute *c, double *ns, uint32_t capacity);
int citron_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src);
void citron_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes);
int citron_begin_prompt(Compute *c);
int citron_begin_extra(Compute *c, unsigned slot);
void citron_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count);
int citron_run_chain(Compute **groups, uint32_t count, int mode);
int citron_run_draft(Compute *c, uint32_t inject_mode);
int citron_run_target(Compute **groups, uint32_t count, int head, uint32_t mode, int restore, int checkpoint);
