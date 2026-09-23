crate(
    NAME axera_vin
    TYPE SHARED
    DEPS
        axera_sys
        axera_pool
        axera_frame
    PRIVATE_DEPS
        axera::sys
        axera::proton
)

# Tests exercise the SDK interop header, which names vendor types.
foreach(_test IN ITEMS axera_vin_vin_test axera_vin_convert_test)
    if(TARGET ${_test})
        target_link_libraries(${_test} PRIVATE axera::proton axera::sys)
    endif()
endforeach()
