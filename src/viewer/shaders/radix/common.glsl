// Adapted from the MIT radix sorter by jaesung-cs, as used in VkSplat.
// See LICENSE in this directory.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#define ZSPLAT_LINEAR_DISPATCH
#include "../bindings.glsl"

layout(local_size_x = 256) in;
layout(set = 0, binding = 7, std430) buffer RadixScratch { uint histogram[]; };

const uint digits = 256;
const uint lanes = 256;
const uint wave = 32;
const uint waves = lanes / wave;
const uint keys_per_lane = 8;
const uint partition_size = lanes * keys_per_lane;

uint radix_index() {
    return gl_SubgroupID * wave + gl_SubgroupInvocationID;
}

uvec4 load_entry(uint index) {
    if (index >= work.size) return uvec4(0xffffffffu);
    return work.step == 0 ? entries[index] : merge_entries[index];
}

uint digit_of(uvec4 key) {
    return (key[2 - work.width / 4] >> (8 * (work.width % 4))) & 255;
}

uint partition_histogram(uint digit, uint partition_id) {
    return digits + digit * work.capacity + partition_id;
}

shared uint wave_totals[waves];
shared uint group_total;

uint workgroup_exclusive(uint value, out uint total) {
    uint first = subgroupExclusiveAdd(value);
    uint wave_sum = subgroupAdd(value);
    if (subgroupElect()) wave_totals[gl_SubgroupID] = wave_sum;
    barrier();
    // Eight subgroup sums fit in the first subgroup.
    if (gl_SubgroupID == 0) {
        uint lane = gl_SubgroupInvocationID;
        uint sum = lane < waves ? wave_totals[lane] : 0;
        uint prefix = subgroupExclusiveAdd(sum);
        uint combined = subgroupAdd(sum);
        if (lane < waves) wave_totals[lane] = prefix;
        if (lane == 0) group_total = combined;
    }
    barrier();
    first += wave_totals[gl_SubgroupID];
    total = group_total;
    barrier();
    return first;
}
