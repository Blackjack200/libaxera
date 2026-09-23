crate(
    NAME axera_frame
    TYPE SHARED
    DEPS
        axera_sys
        axera_pool
    PRIVATE_DEPS
        axera::sys
)

# These tests exercise the SDK interop header, which names SDK structs.
foreach(_sdk_test IN ITEMS axera_frame_sdk_test axera_frame_stride_test)
    if(TARGET ${_sdk_test})
        target_link_libraries(${_sdk_test} PRIVATE axera::sys)
    endif()
endforeach()
