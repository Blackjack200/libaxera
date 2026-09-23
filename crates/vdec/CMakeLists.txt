crate(
    NAME axera_vdec
    TYPE SHARED
    DEPS
        axera_sys
        axera_pool
        axera_frame
    PRIVATE_DEPS
        axera::sys
        axera::vdec
)

if(TARGET axera_vdec_vdec_test)
    # Round-trip tests decode what the encoder produced, and feed IVPS.
    target_link_libraries(axera_vdec_vdec_test PRIVATE axera_venc axera_ivps)
endif()
