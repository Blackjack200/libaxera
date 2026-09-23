crate(
    NAME axera_ive
    TYPE SHARED
    DEPS
        axera_sys
        axera_frame
        axera_engine
    PRIVATE_DEPS
        axera::sys
        axera::ive
)
