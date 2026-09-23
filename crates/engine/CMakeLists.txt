crate(
    NAME axera_engine
    TYPE SHARED
    DEPS
        axera_sys
    PRIVATE_DEPS
        axera::sys
        axera::engine
)
