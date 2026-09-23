# =============================================================================
# Axera AX650 SDK as imported targets
#
# The SDK lives in the target sysroot under /soc (see the cross toolchain,
# which appends /soc to CMAKE_PREFIX_PATH in target coordinates):
#
#   /soc/include/ax_*.h    headers of the firmware's MSP release (V3.6.2)
#   /soc/lib/libax_*.so    firmware libraries, matching the kernel drivers
#
# Headers and libraries must come from the same MSP release: the libraries
# talk to the kernel drivers through the structs these headers define.
#
# Every SDK library becomes `axera::<component>`, carrying the SDK include
# directory as a SYSTEM include so vendor headers never trip our warnings.
# =============================================================================

include_guard(GLOBAL)

find_path(AXERA_INCLUDE_DIR
    NAMES ax_sys_api.h
    PATH_SUFFIXES include
    NO_CMAKE_ENVIRONMENT_PATH
    NO_SYSTEM_ENVIRONMENT_PATH
    REQUIRED
    DOC "Axera SDK include directory"
)

function(axera_import COMPONENT)
    set(_target "axera::${COMPONENT}")
    if(TARGET "${_target}")
        return()
    endif()

    string(TOUPPER "${COMPONENT}" _upper)
    find_library(AXERA_${_upper}_LIBRARY
        NAMES "ax_${COMPONENT}"
        REQUIRED
        DOC "Axera ${COMPONENT} library"
    )

    add_library("${_target}" SHARED IMPORTED GLOBAL)
    set_target_properties("${_target}" PROPERTIES
        IMPORTED_LOCATION "${AXERA_${_upper}_LIBRARY}"
    )
    target_include_directories("${_target}" SYSTEM INTERFACE "${AXERA_INCLUDE_DIR}")
    message(STATUS "Axera ${COMPONENT}: ${AXERA_${_upper}_LIBRARY}")
endfunction()

foreach(_component IN ITEMS
        sys ivps engine interpreter ive venc vdec vo proton 3a mipi audio audio_3a avs avscali ives skel
        cipher efuse dmadim dmaxor dsp dsp_cv nt_ctrl nt_stream pcie_dma pcie_msg utility pkg comm)
    axera_import(${_component})
endforeach()

# Run-time dependencies between SDK libraries (their DT_NEEDED entries).
target_link_libraries(axera::engine INTERFACE axera::interpreter)
target_link_libraries(axera::ive INTERFACE axera::ivps axera::engine)
target_link_libraries(axera::venc INTERFACE axera::ivps)
target_link_libraries(axera::mipi INTERFACE axera::sys) # used but not in its DT_NEEDED
target_link_libraries(axera::proton INTERFACE axera::engine axera::sys)
target_link_libraries(axera::avs INTERFACE axera::sys axera::ivps)
target_link_libraries(axera::skel INTERFACE axera::sys axera::ivps axera::venc axera::engine)
target_link_libraries(axera::dsp_cv INTERFACE axera::dsp)
target_link_libraries(axera::nt_ctrl INTERFACE axera::proton)
target_link_libraries(axera::nt_stream INTERFACE axera::proton axera::venc)
