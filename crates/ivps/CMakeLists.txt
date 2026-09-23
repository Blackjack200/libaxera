crate(
    NAME axera_ivps
    TYPE SHARED
    DEPS
        axera_sys
        axera_pool
        axera_frame
    PRIVATE_DEPS
        axera::sys
        axera::ivps
)
