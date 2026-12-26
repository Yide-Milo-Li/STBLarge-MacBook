#include "vk_runtime.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace stbl_vk {

static void vk_check(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed (VkResult=" + std::to_string(r) + ")");
    }
}

static bool has_ext(const std::vector<VkExtensionProperties> &exts, const char *name) {
    for (const auto &e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

VkContext::~VkContext() { destroy(); }

void VkContext::init(int device_index) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "stblarge-vk";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName = "stblarge-vk";
    app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

    uint32_t ndev = 0;
    vk_check(vkEnumeratePhysicalDevices(instance_, &ndev, nullptr), "vkEnumeratePhysicalDevices(count)");
    if (ndev == 0) throw std::runtime_error("No Vulkan physical devices found");
    std::vector<VkPhysicalDevice> devs(ndev);
    vk_check(vkEnumeratePhysicalDevices(instance_, &ndev, devs.data()), "vkEnumeratePhysicalDevices");
    if (device_index < 0 || (uint32_t)device_index >= ndev) device_index = 0;
    phys_ = devs[device_index];

    VkPhysicalDeviceSubgroupProperties sg{};
    sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{};
    host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    host_props.pNext = &sg;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &host_props;
    vkGetPhysicalDeviceProperties2(phys_, &props2);

    device_name_ = props2.properties.deviceName;
    api_version_ = props2.properties.apiVersion;
    subgroup_size_ = sg.subgroupSize ? sg.subgroupSize : 32;
    max_storage_range_ = props2.properties.limits.maxStorageBufferRange;
    min_ssbo_offset_align_ = props2.properties.limits.minStorageBufferOffsetAlignment
                                 ? (size_t)props2.properties.limits.minStorageBufferOffsetAlignment
                                 : 256;

    uint32_t nexts = 0;
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &nexts, nullptr);
    std::vector<VkExtensionProperties> dev_exts(nexts);
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &nexts, dev_exts.data());

    std::vector<const char *> enabled_exts;
    if (has_ext(dev_exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        has_budget_ext_ = true;
        enabled_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }
    if (has_ext(dev_exts, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) {
        has_ext_host_mem_ = true;
        min_host_import_align_ = host_props.minImportedHostPointerAlignment
                                     ? (size_t)host_props.minImportedHostPointerAlignment
                                     : 4096;
        if (min_host_import_align_ < 4096) min_host_import_align_ = 4096;
        enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    }

#if defined(VK_KHR_cooperative_matrix) && defined(VK_KHR_shader_bfloat16)
    const bool has_coop_ext = has_ext(dev_exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool has_bf16_ext = has_ext(dev_exts, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
#endif

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nqf, qfs.data());
    bool found_q = false;
    for (uint32_t i = 0; i < nqf; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            queue_family_ = i;
            found_q = true;
            break;
        }
    }
    if (!found_q) throw std::runtime_error("No Vulkan compute queue family found");

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
    const uint32_t want_cached = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const uint32_t want_coh = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const uint32_t want_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    int best = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mp.memoryTypes[i].propertyFlags & want_cached) == want_cached) { best = (int)i; break; }
    }
    if (best < 0) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mp.memoryTypes[i].propertyFlags & want_coh) == want_coh) { best = (int)i; break; }
        }
    }
    if (best < 0) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((mp.memoryTypes[i].propertyFlags & want_vis) == want_vis) { best = (int)i; break; }
        }
    }
    if (best < 0) throw std::runtime_error("No host-visible coherent Vulkan memory type found");
    unified_mem_type_ = (uint32_t)best;
    unified_heap_idx_ = mp.memoryTypes[best].heapIndex;
    mem_type_flags_ = mp.memoryTypes[best].propertyFlags;

    // Query supported features
#if defined(VK_KHR_cooperative_matrix) && defined(VK_KHR_shader_bfloat16)
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR avail_coop{};
    avail_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceShaderBfloat16FeaturesKHR avail_bf16{};
    avail_bf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
#endif
    VkPhysicalDeviceVulkan11Features avail11{};
    avail11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features avail12{};
    avail12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features avail13{};
    avail13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

    void *chain = &avail11;
    avail12.pNext = chain; chain = &avail12;
    avail13.pNext = chain; chain = &avail13;
#if defined(VK_KHR_cooperative_matrix) && defined(VK_KHR_shader_bfloat16)
    if (has_coop_ext) { avail_coop.pNext = chain; chain = &avail_coop; }
    if (has_bf16_ext) { avail_bf16.pNext = chain; chain = &avail_bf16; }
#endif

    VkPhysicalDeviceFeatures2 avail2{};
    avail2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    avail2.pNext = chain;
    vkGetPhysicalDeviceFeatures2(phys_, &avail2);

    VkPhysicalDeviceVulkan11Features feat11{};
    feat11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    feat11.storageBuffer16BitAccess = avail11.storageBuffer16BitAccess;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.storageBuffer8BitAccess = avail12.storageBuffer8BitAccess;
    feat12.shaderInt8 = avail12.shaderInt8;
    feat12.shaderFloat16 = avail12.shaderFloat16;
    feat12.vulkanMemoryModel = avail12.vulkanMemoryModel;
    feat12.vulkanMemoryModelDeviceScope = avail12.vulkanMemoryModelDeviceScope;

    VkPhysicalDeviceVulkan13Features feat13{};
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.subgroupSizeControl = avail13.subgroupSizeControl;
    feat13.maintenance4 = avail13.maintenance4;

    void *en_chain = &feat11;
    feat12.pNext = en_chain; en_chain = &feat12;
    feat13.pNext = en_chain; en_chain = &feat13;

#if defined(VK_KHR_cooperative_matrix) && defined(VK_KHR_shader_bfloat16)
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR feat_coop{};
    feat_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceShaderBfloat16FeaturesKHR feat_bf16{};
    feat_bf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;

    if (has_coop_ext && avail_coop.cooperativeMatrix &&
        has_bf16_ext && avail_bf16.shaderBFloat16Type && avail_bf16.shaderBFloat16CooperativeMatrix &&
        avail12.vulkanMemoryModel) {
        enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        enabled_exts.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
        feat_coop.cooperativeMatrix = VK_TRUE;
        feat_coop.pNext = en_chain; en_chain = &feat_coop;
        feat_bf16.shaderBFloat16Type = VK_TRUE;
        feat_bf16.shaderBFloat16CooperativeMatrix = VK_TRUE;
        feat_bf16.pNext = en_chain; en_chain = &feat_bf16;
        has_bf16_coopmat_ = true;
    }
#endif

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = en_chain;
    feat2.features.shaderInt64 = avail2.features.shaderInt64;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)enabled_exts.size();
    dci.ppEnabledExtensionNames = enabled_exts.data();

    vk_check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    if (has_ext_host_mem_) {
        pfn_get_host_ptr_props_ = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(
            device_, "vkGetMemoryHostPointerPropertiesEXT");
        if (!pfn_get_host_ptr_props_) has_ext_host_mem_ = false;
    }

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;
    vk_check(vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_), "vkCreateCommandPool");

    VkCommandBuffer bufs[kCmdRing]{};
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = kCmdRing;
    vk_check(vkAllocateCommandBuffers(device_, &cbai, bufs), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 2048;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 512;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;

    for (uint32_t i = 0; i < kCmdRing; i++) {
        ring_[i].cmd = bufs[i];
        vk_check(vkCreateFence(device_, &fci, nullptr, &ring_[i].fence), "vkCreateFence");
        vk_check(vkCreateDescriptorPool(device_, &dpci, nullptr, &ring_[i].desc_pool), "vkCreateDescriptorPool");
        ring_[i].inflight = false;
    }
    cur_slot_ = 0;
    next_slot_ = 0;
}

void VkContext::destroy() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        for (uint32_t i = 0; i < kCmdRing; i++) {
            if (ring_[i].desc_pool) vkDestroyDescriptorPool(device_, ring_[i].desc_pool, nullptr);
            if (ring_[i].fence) vkDestroyFence(device_, ring_[i].fence, nullptr);
            ring_[i] = CmdSlot{};
        }
        if (cmd_pool_) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        cmd_pool_ = VK_NULL_HANDLE;
        cur_slot_ = 0;
        next_slot_ = 0;
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

HeapBudget VkContext::query_budget() const {
    HeapBudget out{};
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp2{};
    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    if (has_budget_ext_) mp2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys_, &mp2);

    out.heap_size = mp2.memoryProperties.memoryHeaps[unified_heap_idx_].size;
    if (has_budget_ext_) {
        out.has_budget_ext = true;
        out.heap_budget = budget.heapBudget[unified_heap_idx_];
        out.heap_usage = budget.heapUsage[unified_heap_idx_];
    } else {
        out.heap_budget = out.heap_size;
    }
    return out;
}

size_t VkContext::compute_expert_cache_slots(size_t resident_bytes, size_t slot_bytes,
                                             size_t headroom_bytes) const {
    if (slot_bytes == 0) return 0;
    const HeapBudget hb = query_budget();
    const uint64_t avail = hb.heap_budget > hb.heap_usage ? (hb.heap_budget - hb.heap_usage) : 0;
    const uint64_t reserved = (uint64_t)resident_bytes + (uint64_t)headroom_bytes;
    if (avail <= reserved) return 0;
    return (size_t)((avail - reserved) / slot_bytes);
}

VkBuf VkContext::alloc_buffer(size_t size, bool try_host_import) {
    if (size == 0) size = 16;
    const size_t align = has_ext_host_mem_ ? min_host_import_align_ : 4096;
    const size_t aligned_size = ((size + align - 1) / align) * align;

    VkBuf b{};
    b.size = size;
    b.coherent = (mem_type_flags_ & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

    VkExternalMemoryBufferCreateInfo ext_bci{};
    ext_bci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = aligned_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (try_host_import && has_ext_host_mem_) {
        void *host_ptr = nullptr;
        if (posix_memalign(&host_ptr, align, aligned_size) == 0 && host_ptr != nullptr) {
            std::memset(host_ptr, 0, aligned_size);
            bci.pNext = &ext_bci;
            if (vkCreateBuffer(device_, &bci, nullptr, &b.buffer) == VK_SUCCESS) {
                VkMemoryRequirements req{};
                vkGetBufferMemoryRequirements(device_, b.buffer, &req);

                VkMemoryHostPointerPropertiesEXT hp{};
                hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
                if (pfn_get_host_ptr_props_(device_,
                                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                            host_ptr, &hp) == VK_SUCCESS) {
                    uint32_t mask = req.memoryTypeBits & hp.memoryTypeBits;
                    int chosen = -1;
                    if (mask & (1u << unified_mem_type_)) {
                        chosen = (int)unified_mem_type_;
                    } else if (mask != 0) {
                        for (uint32_t i = 0; i < 32; i++) {
                            if (mask & (1u << i)) { chosen = (int)i; break; }
                        }
                    }
                    if (chosen >= 0) {
                        VkImportMemoryHostPointerInfoEXT imp{};
                        imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
                        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                        imp.pHostPointer = host_ptr;

                        VkMemoryAllocateInfo mai{};
                        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                        mai.pNext = &imp;
                        mai.allocationSize = ((req.size + align - 1) / align) * align;
                        mai.memoryTypeIndex = (uint32_t)chosen;
                        if (mai.allocationSize <= aligned_size &&
                            vkAllocateMemory(device_, &mai, nullptr, &b.memory) == VK_SUCCESS) {
                            if (vkBindBufferMemory(device_, b.buffer, b.memory, 0) == VK_SUCCESS) {
                                b.mapped = host_ptr;
                                b.imported_host = host_ptr;
                                b.host_imported = true;
                                return b;
                            }
                            vkFreeMemory(device_, b.memory, nullptr);
                            b.memory = VK_NULL_HANDLE;
                        }
                    }
                }
                vkDestroyBuffer(device_, b.buffer, nullptr);
                b.buffer = VK_NULL_HANDLE;
            }
            std::free(host_ptr);
        }
        bci.pNext = nullptr;
    }

    vk_check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), "vkCreateBuffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, b.buffer, &req);

    uint32_t mem_idx = unified_mem_type_;
    if (!(req.memoryTypeBits & (1u << mem_idx))) {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
        bool ok = false;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                mem_idx = i;
                b.coherent = (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                ok = true;
                break;
            }
        }
        if (!ok) {
            vkDestroyBuffer(device_, b.buffer, nullptr);
            throw std::runtime_error("No compatible host-visible memory type for buffer");
        }
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;
    vk_check(vkAllocateMemory(device_, &mai, nullptr, &b.memory), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), "vkBindBufferMemory");
    vk_check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
    return b;
}

void VkContext::free_buffer(VkBuf &buf) {
    if (buf.buffer) vkDestroyBuffer(device_, buf.buffer, nullptr);
    if (buf.memory) {
        if (buf.mapped && !buf.host_imported) vkUnmapMemory(device_, buf.memory);
        vkFreeMemory(device_, buf.memory, nullptr);
    }
    if (buf.imported_host) std::free(buf.imported_host);
    buf = VkBuf{};
}

void VkContext::flush(const VkBuf &buf, size_t offset, size_t size) {
    if (buf.coherent || !buf.memory) return;
    VkMappedMemoryRange r{};
    r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    r.memory = buf.memory;
    r.offset = offset;
    r.size = size;
    vk_check(vkFlushMappedMemoryRanges(device_, 1, &r), "vkFlushMappedMemoryRanges");
}

void VkContext::invalidate(const VkBuf &buf, size_t offset, size_t size) {
    if (buf.coherent || !buf.memory) return;
    VkMappedMemoryRange r{};
    r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    r.memory = buf.memory;
    r.offset = offset;
    r.size = size;
    vk_check(vkInvalidateMappedMemoryRanges(device_, 1, &r), "vkInvalidateMappedMemoryRanges");
}

VkPipelineHandle VkContext::load_pipeline(const std::string &spv_path, uint32_t num_buffers,
                                          uint32_t push_size) {
    return load_pipeline_spec(spv_path, num_buffers, push_size, 0u);
}

VkPipelineHandle VkContext::load_pipeline_spec(const std::string &spv_path, uint32_t num_buffers,
                                               uint32_t push_size, uint32_t spec_u32) {
    std::ifstream ifs(spv_path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open SPIR-V file: " + spv_path);
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) throw std::runtime_error("Invalid SPIR-V size: " + spv_path);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> code((size_t)sz / 4);
    if (!ifs.read((char *)code.data(), sz)) throw std::runtime_error("Failed reading SPIR-V: " + spv_path);

    VkPipelineHandle p{};
    p.num_buffers = num_buffers;
    p.push_size = push_size;

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = (size_t)sz;
    smci.pCode = code.data();
    vk_check(vkCreateShaderModule(device_, &smci, nullptr, &p.shader), "vkCreateShaderModule");

    std::vector<VkDescriptorSetLayoutBinding> bindings(num_buffers);
    for (uint32_t i = 0; i < num_buffers; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_buffers;
    dslci.pBindings = bindings.data();
    vk_check(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_size;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p.dsl;
    if (push_size > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    vk_check(vkCreatePipelineLayout(device_, &plci, nullptr, &p.layout), "vkCreatePipelineLayout");

    VkSpecializationMapEntry spec_entry{};
    spec_entry.constantID = 0;
    spec_entry.offset = 0;
    spec_entry.size = sizeof(uint32_t);
    VkSpecializationInfo spec_info{};
    spec_info.mapEntryCount = 1;
    spec_info.pMapEntries = &spec_entry;
    spec_info.dataSize = sizeof(uint32_t);
    spec_info.pData = &spec_u32;

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = p.shader;
    cpci.stage.pName = "main";
    if (spec_u32 > 0u) cpci.stage.pSpecializationInfo = &spec_info;
    cpci.layout = p.layout;
    vk_check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipeline),
             "vkCreateComputePipelines");
    return p;
}

void VkContext::destroy_pipeline(VkPipelineHandle &p) {
    if (p.pipeline) vkDestroyPipeline(device_, p.pipeline, nullptr);
    if (p.layout) vkDestroyPipelineLayout(device_, p.layout, nullptr);
    if (p.dsl) vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
    if (p.shader) vkDestroyShaderModule(device_, p.shader, nullptr);
    p = VkPipelineHandle{};
}

void VkContext::reset_desc_pool() {
    vk_check(vkResetDescriptorPool(device_, ring_[cur_slot_].desc_pool, 0), "vkResetDescriptorPool");
}

void VkContext::begin_cmd() {
    cur_slot_ = next_slot_ % kCmdRing;
    next_slot_ = (next_slot_ + 1u) % kCmdRing;
    CmdSlot &sl = ring_[cur_slot_];
    if (sl.inflight) {
        vk_check(vkWaitForFences(device_, 1, &sl.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(slot)");
        sl.inflight = false;
    }
    reset_desc_pool();
    vk_check(vkResetCommandBuffer(sl.cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(sl.cmd, &bi), "vkBeginCommandBuffer");
}

void VkContext::dispatch_slices(const VkPipelineHandle &p, const std::vector<VkBufSlice> &slices,
                                const void *push_data, uint32_t push_size,
                                uint32_t gx, uint32_t gy, uint32_t gz) {
    if (slices.size() != p.num_buffers || slices.size() > 16) {
        throw std::runtime_error("Descriptor buffer slice count mismatch");
    }
    CmdSlot &sl = ring_[cur_slot_];
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = sl.desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p.dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(device_, &dsai, &dset), "vkAllocateDescriptorSets");

    VkDescriptorBufferInfo infos[16];
    VkWriteDescriptorSet writes[16];
    const uint32_t nb = (uint32_t)slices.size();
    for (uint32_t i = 0; i < nb; i++) {
        infos[i].buffer = slices[i].buf->buffer;
        infos[i].offset = slices[i].offset;
        infos[i].range = slices[i].range;

        writes[i] = VkWriteDescriptorSet{};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, nb, writes, 0, nullptr);

    vkCmdBindPipeline(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(sl.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &dset, 0, nullptr);
    if (push_data && push_size > 0) {
        vkCmdPushConstants(sl.cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
    }
    vkCmdDispatch(sl.cmd, gx, gy, gz);
}

void VkContext::dispatch(const VkPipelineHandle &p, const std::vector<const VkBuf *> &bufs,
                         const void *push_data, uint32_t push_size,
                         uint32_t gx, uint32_t gy, uint32_t gz) {
    std::vector<VkBufSlice> slices(bufs.size());
    for (size_t i = 0; i < bufs.size(); i++) {
        slices[i] = {bufs[i], 0, VK_WHOLE_SIZE};
    }
    dispatch_slices(p, slices, push_data, push_size, gx, gy, gz);
}

void VkContext::copy_buffer(const VkBuf &src, VkDeviceSize src_off,
                            const VkBuf &dst, VkDeviceSize dst_off, VkDeviceSize size) {
    VkBufferCopy region{};
    region.srcOffset = src_off;
    region.dstOffset = dst_off;
    region.size = size;
    vkCmdCopyBuffer(ring_[cur_slot_].cmd, src.buffer, dst.buffer, 1, &region);
}

void VkContext::barrier() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(ring_[cur_slot_].cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkContext::end_submit() {
    CmdSlot &sl = ring_[cur_slot_];
    // Single end-of-cmdbuf flush for host-coherent readback (avoids flushing L2 on every internal barrier!)
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(sl.cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    vk_check(vkEndCommandBuffer(sl.cmd), "vkEndCommandBuffer");
    vk_check(vkResetFences(device_, 1, &sl.fence), "vkResetFences");

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &sl.cmd;
    vk_check(vkQueueSubmit(queue_, 1, &si, sl.fence), "vkQueueSubmit");
    sl.inflight = true;
}

void VkContext::wait_all() {
    VkFence fences[kCmdRing];
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < kCmdRing; i++) {
        if (ring_[i].inflight) fences[cnt++] = ring_[i].fence;
    }
    if (cnt > 0) {
        vk_check(vkWaitForFences(device_, cnt, fences, VK_TRUE, UINT64_MAX), "vkWaitForFences(all)");
        for (uint32_t i = 0; i < kCmdRing; i++) ring_[i].inflight = false;
    }
}

void VkContext::end_and_wait() {
    end_submit();
    wait_all();
}

void VkContext::run_sync(const VkPipelineHandle &p, const std::vector<const VkBuf *> &bufs,
                         const void *push_data, uint32_t push_size,
                         uint32_t gx, uint32_t gy, uint32_t gz) {
    begin_cmd();
    dispatch(p, bufs, push_data, push_size, gx, gy, gz);
    barrier();
    end_and_wait();
}

void VkContext::run_sync_slices(const VkPipelineHandle &p, const std::vector<VkBufSlice> &slices,
                                const void *push_data, uint32_t push_size,
                                uint32_t gx, uint32_t gy, uint32_t gz) {
    begin_cmd();
    dispatch_slices(p, slices, push_data, push_size, gx, gy, gz);
    barrier();
    end_and_wait();
}

}  // namespace stbl_vk
