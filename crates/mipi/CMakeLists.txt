crate(
    NAME axera_mipi
    TYPE SHARED
    DEPS
        axera_sys
    PRIVATE_DEPS
        axera::sys
        axera::mipi
)

# The tests exercise the SDK interop header, which names vendor types.
if(TARGET axera_mipi_mipi_test)
    # libax_mipi uses AX_SYS_LogOutput_Ex without a DT_NEEDED on libax_sys.
    target_link_libraries(axera_mipi_mipi_test PRIVATE axera::mipi axera::sys)
endif()
