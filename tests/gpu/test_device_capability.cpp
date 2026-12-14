// Which GPUs run the binary's sm_120a code (gpu::device_has_sm120_instructions): compute capability 12.0 only. The
// binary also holds sm_80 code for the bf16 path (CMakeLists.txt; the A100 of the Berzelius cluster), where FP8 is
// refused (policy_set_fp8). Needs no GPU: the rule reads the capability recorded in a Device.
#include "gpu/device.hpp"
#include "tests/harness/test_harness.hpp"

namespace {
bool has_sm120(int major, int minor) {
    spc::gpu::Device device;
    device.compute_capability_major = major;
    device.compute_capability_minor = minor;
    return spc::gpu::device_has_sm120_instructions(device);
}
}  // namespace

TEST_CASE(only_compute_capability_12_0_runs_the_sm120a_code) {
    CHECK(has_sm120(12, 0));   // RTX 5090, RTX PRO 6000
    CHECK(!has_sm120(8, 0));   // A100
    CHECK(!has_sm120(8, 9));   // has FP8, but the binary holds no sm_89 code
    CHECK(!has_sm120(9, 0));   // H100
    CHECK(!has_sm120(10, 0));  // B200: another architecture
    CHECK(!has_sm120(12, 1));  // sm_120a code is specific to 12.0
    CHECK(!has_sm120(0, 0));   // a Device that was never opened
}
