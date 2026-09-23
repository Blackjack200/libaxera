crate(
    NAME axera_dma
    TYPE SHARED
    DEPS
        axera_sys
    PRIVATE_DEPS
        axera::sys
        axera::dmadim
        axera::dmaxor
)
