// Tests of src/wandb/spawn_close.hpp: a child started with posix_spawn keeps the descriptors below the given one
// and loses those from it upwards, through the native glibc call (2.34 and newer) and through the /proc listing that
// older glibc (the Berzelius cluster's 2.28) uses. The child is /bin/sh, which reports through its exit status
// whether /proc/self/fd/<n> exists.
#include "tests/harness/test_harness.hpp"
#include "wandb/spawn_close.hpp"

#include <format>
#include <string>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

namespace {

struct TwoPipes {
    int low[2] = {-1, -1};   // must stay open in the child
    int high[2] = {-1, -1};  // must be closed in the child
    TwoPipes() {
        REQUIRE(::pipe(low) == 0);  // no O_CLOEXEC: without a close action the child inherits them
        REQUIRE(::pipe(high) == 0);
        REQUIRE(high[0] > low[1] && high[1] > low[1]);
    }
    ~TwoPipes() {
        for (int descriptor : {low[0], low[1], high[0], high[1]}) ::close(descriptor);
    }
    int lowest_to_close() const { return high[0] < high[1] ? high[0] : high[1]; }
};

enum class CloseWith { nothing, native_or_fallback, listing };

// Exit status of a shell that checks which of the pipes' descriptors it has: 0 when the low ones are open and the
// high ones closed, 1 when the high ones are open too, 2 when a low one is missing.
int child_status(const TwoPipes &pipes, CloseWith how) {
    std::string script = std::format(
        "for n in {} {}; do test -e /proc/self/fd/$n || exit 2; done; "
        "for n in {} {}; do test -e /proc/self/fd/$n && exit 1; done; exit 0",
        pipes.low[0], pipes.low[1], pipes.high[0], pipes.high[1]);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (how == CloseWith::native_or_fallback) spc::spawn_actions_close_from(&actions, pipes.lowest_to_close());
    if (how == CloseWith::listing) REQUIRE(spc::spawn_actions_close_from_by_listing(&actions, pipes.lowest_to_close()));
    char program[] = "/bin/sh";
    char option[] = "-c";
    char *arguments[] = {program, option, script.data(), nullptr};
    pid_t child = -1;
    int spawn_error = ::posix_spawn(&child, program, &actions, nullptr, arguments, environ);
    posix_spawn_file_actions_destroy(&actions);
    REQUIRE(spawn_error == 0);
    int status = 0;
    REQUIRE(::waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    return WEXITSTATUS(status);
}

}  // namespace

TEST_CASE(without_a_close_action_the_child_inherits_every_pipe) {
    TwoPipes pipes;
    CHECK_EQ(child_status(pipes, CloseWith::nothing), 1);  // the shell's check can see an open descriptor
}

TEST_CASE(close_from_keeps_the_lower_descriptors_and_closes_the_rest) {
    TwoPipes pipes;
    CHECK_EQ(child_status(pipes, CloseWith::native_or_fallback), 0);
}

TEST_CASE(the_proc_listing_fallback_does_the_same) {
    TwoPipes pipes;
    CHECK_EQ(child_status(pipes, CloseWith::listing), 0);
}

TEST_CASE(the_listing_closes_nothing_below_the_given_descriptor) {
    // From a descriptor above all open ones, the listing adds no close action at all.
    TwoPipes pipes;
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    CHECK(spc::spawn_actions_close_from_by_listing(&actions, 1 << 20));
    posix_spawn_file_actions_destroy(&actions);
    CHECK_EQ(child_status(pipes, CloseWith::nothing), 1);
}
