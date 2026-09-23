crate(
    NAME axera_venc
    TYPE SHARED
    DEPS
        axera_sys
        axera_pool
        axera_frame
    PRIVATE_DEPS
        axera::sys
        axera::venc
)

# libax_venc.so calls libexif (exif_data_new, ...) when a frame carries EXIF
# but does not list it as DT_NEEDED, so the process dies with "undefined
# symbol" at the first such frame (measured on AX650). Load it with us; no
# symbol of ours refers to it, hence --no-as-needed.
find_library(AXERA_EXIF_LIBRARY NAMES exif REQUIRED DOC "libexif, needed by libax_venc at run time")
target_link_libraries(axera_venc PRIVATE
    "-Wl,--push-state,--no-as-needed" "${AXERA_EXIF_LIBRARY}" "-Wl,--pop-state")

if(TARGET axera_venc_venc_test)
    # Linked-input tests feed the encoder from an IVPS group.
    target_link_libraries(axera_venc_venc_test PRIVATE axera_ivps)
endif()
