#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace stbl_vk {

struct HeapBudget {
    uint64_t heap_size = 0;
    uint64_t heap_budget = 0;
    uint64_t heap_usage = 0;
    bool has_budget_ext = false;
};

struct VkBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = nullptr;
    void *imported_host = nullptr;  // non-null when backed by VK_EXT_external_memory_host
    size_t size = 0;
    bool coherent = true;
    bool host_imported = false;
};

struct VkBufSlice {
    const VkBuf *buf = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize range = VK_WHOLE_SIZE;
};

struct VkPipelineHandle {
    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t num_buffers = 0;
    uint32_t push_size = 0;
};

class VkContext {
public:
    VkContext() = default;
    ~VkContext();
    VkContext(const VkContext &) = delete;
    VkContext &operator=(const VkContext &) = delete;

    void init(int device_index = 0);
    void destroy();

    HeapBudget query_budget() const;
    size_t compute_expert_cache_slots(size_t resident_bytes, size_t slot_bytes,
                                      size_t headroom_bytes) const;

    VkBuf alloc_buffer(size_t size, bool try_host_import = false);
    void free_buffer(VkBuf &buf);

    void flush(const VkBuf &buf, size_t offset = 0, size_t size = VK_WHOLE_SIZE);
    void invalidate(const VkBuf &buf, size_t offset = 0, size_t size = VK_WHOLE_SIZE);

    VkPipelineHandle load_pipeline(const std::string &spv_path, uint32_t num_buffers,
                                   uint32_t push_size);
    VkPipelineHandle load_pipeline_spec(const std::string &spv_path, uint32_t num_buffers,
                                        uint32_t push_size, uint32_t spec_u32);
    void destroy_pipeline(VkPipelineHandle &p);

    // Command batch recording & execution (ring of async command buffers).
    void begin_cmd();
    void dispatch(const VkPipelineHandle &p, const std::vector<const VkBuf *> &bufs,
                  const void *push_data, uint32_t push_size,
                  uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void dispatch_slices(const VkPipelineHandle &p, const std::vector<VkBufSlice> &slices,
                         const void *push_data, uint32_t push_size,
                         uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void copy_buffer(const VkBuf &src, VkDeviceSize src_off,
                     const VkBuf &dst, VkDeviceSize dst_off, VkDeviceSize size);
    void barrier();
    void end_submit();
    void wait_all();
    void end_and_wait();

    void run_sync(const VkPipelineHandle &p, const std::vector<const VkBuf *> &bufs,
                  const void *push_data, uint32_t push_size,
                  uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void run_sync_slices(const VkPipelineHandle &p, const std::vector<VkBufSlice> &slices,
                         const void *push_data, uint32_t push_size,
                         uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);

    const std::string &device_name() const { return device_name_; }
    uint32_t api_version() const { return api_version_; }
    uint32_t subgroup_size() const { return subgroup_size_; }
    uint32_t mem_type_flags() const { return mem_type_flags_; }
    bool has_external_host_mem() const { return has_ext_host_mem_; }
    bool has_bf16_coopmat() const { return has_bf16_coopmat_; }
    size_t min_host_import_align() const { return min_host_import_align_; }
    size_t min_ssbo_offset_align() const { return min_ssbo_offset_align_; }
    uint64_t max_storage_range() const { return max_storage_range_; }

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;

    static constexpr uint32_t kCmdRing = 16;
    struct CmdSlot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorPool desc_pool = VK_NULL_HANDLE;
        bool inflight = false;
    };

    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    CmdSlot ring_[kCmdRing]{};
    uint32_t cur_slot_ = 0;
    uint32_t next_slot_ = 0;

    uint32_t unified_mem_type_ = 0;
    uint32_t unified_heap_idx_ = 0;
    uint32_t mem_type_flags_ = 0;

    std::string device_name_;
    uint32_t api_version_ = 0;
    uint32_t subgroup_size_ = 32;
    uint64_t max_storage_range_ = 0;
    size_t min_ssbo_offset_align_ = 256;
    bool has_budget_ext_ = false;
    bool has_ext_host_mem_ = false;
    bool has_bf16_coopmat_ = false;
    size_t min_host_import_align_ = 4096;

    PFN_vkGetMemoryHostPointerPropertiesEXT pfn_get_host_ptr_props_ = nullptr;

    void reset_desc_pool();
};

}  // namespace stbl_vk
