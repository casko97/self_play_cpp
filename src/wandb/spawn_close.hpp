// Closing every file descriptor from a given one upwards in a child started with posix_spawn.
// glibc 2.34 added posix_spawn_file_actions_addclosefrom_np for this. Older glibc (RHEL 8 has 2.28: the Berzelius
// cluster) lacks it; there the open descriptors are read from /proc/self/fd and each gets its own close action.
// That fallback misses a descriptor another thread opens without O_CLOEXEC between the listing and the spawn: such
// a descriptor stays open in the child, nothing else changes (a close action on a descriptor closed in the meantime
// fails with EBADF in the child, which glibc ignores for descriptors in range).
#pragma once

#include <cstdlib>
#include <vector>

#include <dirent.h>
#include <spawn.h>

namespace spc {

// The fallback, also used by the tests on a glibc that has the native call. Returns false if /proc/self/fd cannot be
// read; the actions then close nothing above the ones added before.
inline bool spawn_actions_close_from_by_listing(posix_spawn_file_actions_t *actions, int lowest_descriptor) {
    DIR *directory = ::opendir("/proc/self/fd");
    if (directory == nullptr) return false;
    const int listing_descriptor = ::dirfd(directory);
    std::vector<int> descriptors;
    while (const dirent *entry = ::readdir(directory)) {
        char *end = nullptr;
        long descriptor = std::strtol(entry->d_name, &end, 10);
        if (end == entry->d_name || *end != '\0') continue;  // "." and ".."
        if (descriptor >= lowest_descriptor && descriptor != listing_descriptor) {
            descriptors.push_back(static_cast<int>(descriptor));
        }
    }
    ::closedir(directory);
    for (int descriptor : descriptors) posix_spawn_file_actions_addclose(actions, descriptor);
    return true;
}

// Adds to `actions` the closing of every descriptor >= lowest_descriptor in the child.
inline void spawn_actions_close_from(posix_spawn_file_actions_t *actions, int lowest_descriptor) {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    posix_spawn_file_actions_addclosefrom_np(actions, lowest_descriptor);
#else
    spawn_actions_close_from_by_listing(actions, lowest_descriptor);
#endif
}

}  // namespace spc
