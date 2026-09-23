crate(
    NAME axera_isp
    TYPE SHARED
    DEPS
        axera_sys
        axera_frame
        axera_vin
    PRIVATE_DEPS
        axera::sys
        axera::proton
        axera::3a
)

# Tests and the IQ example use the SDK interop header, which names vendor types.
foreach(_target IN ITEMS axera_isp_isp_test axera_isp_param_test axera_isp_isp_iq)
    if(TARGET ${_target})
        target_link_libraries(${_target} PRIVATE axera::proton axera::3a axera::sys)
    endif()
endforeach()

# The camera bring-up example also starts the MIPI receiver.
if(TARGET axera_isp_camera_pipeline)
    target_link_libraries(axera_isp_camera_pipeline PRIVATE axera_mipi)
endif()
