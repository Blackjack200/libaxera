crate(
    NAME axera_dsp
    TYPE SHARED
    DEPS
        axera_sys
        axera_frame
    PRIVATE_DEPS
        axera::sys
        axera::dsp
        axera::dsp_cv
)
