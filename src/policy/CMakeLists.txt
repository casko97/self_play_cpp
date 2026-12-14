# policy: the Drive policy on the GPU (parameter layout, forward and backward passes, parameter files).
if(NOT SPC_ENABLE_CUDA OR NOT TARGET spc_io)
    return()
endif()
spc_add_library(spc_policy SOURCES policy.cpp policy_init.cpp policy_io.cpp policy_host.cpp LIBS spc_gpu spc_io)
