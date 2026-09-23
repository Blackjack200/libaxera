# =============================================================================
# Compiler specification for the complete Talos build tree
#
# Compiler, linker, architecture, IPO, and PIC policy is global by design.
# Exceptional targets may only relax warnings through an explicit whitelist.
# =============================================================================

include_guard(GLOBAL)

include(CheckIPOSupported)

# ---------------------------------------------------------------------------
# Compiler cache
# ---------------------------------------------------------------------------
option(ENABLE_SCCACHE "Enable compiler caching via sccache" ON)

if(ENABLE_SCCACHE)
    find_program(SCCACHE_PROGRAM sccache)
    if(SCCACHE_PROGRAM)
        message(STATUS "sccache: ${SCCACHE_PROGRAM}")
        if(NOT CMAKE_C_COMPILER_LAUNCHER)
            set(CMAKE_C_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}" CACHE STRING "" FORCE)
        endif()
        if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
            set(CMAKE_CXX_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}" CACHE STRING "" FORCE)
        endif()
    else()
        message(STATUS "sccache not found — building without compiler cache")
    endif()
else()
    message(STATUS "sccache disabled")
endif()

# ---------------------------------------------------------------------------
# LTO / IPO
# ---------------------------------------------------------------------------
option(ENABLE_LTO "Enable link-time optimization" ON)

if(ENABLE_LTO)
    check_ipo_supported(RESULT _talos_ipo_supported OUTPUT _talos_ipo_error)
    if(_talos_ipo_supported)
        message(STATUS "LTO/IPO: enabled for Release")
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    else()
        message(STATUS "LTO/IPO: not supported — ${_talos_ipo_error}")
    endif()
else()
    message(STATUS "LTO/IPO: disabled")
endif()

# ---------------------------------------------------------------------------
# Position-independent code (always on for shared libs + ASLR)
# ---------------------------------------------------------------------------
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# Architecture tuning (native / cross)
# ---------------------------------------------------------------------------
if(CMAKE_CROSSCOMPILING)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        list(APPEND _talos_arch_flags
            -mcpu=cortex-a55
            -mno-outline-atomics
        )
    endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND _talos_arch_flags
        -mcpu=native
    )
else()
    list(APPEND _talos_arch_flags
        -march=native
        -mtune=native
    )
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    list(APPEND _talos_arch_flags
        -fvectorize
        -fslp-vectorize
    )
endif()

# ---------------------------------------------------------------------------
# Debug info (always on: dsymutil strips at install for release builds)
# ---------------------------------------------------------------------------
list(APPEND _talos_compile_flags -g)

# ---------------------------------------------------------------------------
# Per-config optimisation profile
# ---------------------------------------------------------------------------
option(TALOS_FAST_DEBUG "Debug builds prioritise compile speed" ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    if(TALOS_FAST_DEBUG)
        list(APPEND _talos_compile_flags
            $<$<CONFIG:Debug>:-O2>
            $<$<CONFIG:Debug>:-fno-omit-frame-pointer>
            $<$<CONFIG:Debug>:-fno-math-errno>
            $<$<CONFIG:Debug>:-ffp-contract=fast>
        )
    endif()

    list(APPEND _talos_compile_flags
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Release>:-funroll-loops>
        $<$<CONFIG:Release>:-ffp-contract=fast>
        $<$<CONFIG:Release>:-fno-math-errno>
        $<$<CONFIG:Release>:-fomit-frame-pointer>
        $<$<CONFIG:Release>:-fdata-sections>
        $<$<CONFIG:Release>:-ffunction-sections>
    )

    if(NOT APPLE)
        list(APPEND _talos_compile_flags
            $<$<CONFIG:Release>:-fno-plt>
        )
    endif()
endif()

# ---------------------------------------------------------------------------
# Linker gc-sections
# ---------------------------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    if(APPLE)
        list(APPEND _talos_link_flags -Wl,-dead_strip)
    else()
        list(APPEND _talos_link_flags -Wl,--gc-sections)
    endif()
endif()

# ---------------------------------------------------------------------------
# Suppress linker warnings globally
#
# Third-party static libraries (e.g. rerun_sdk) may emit benign warnings
# ("was built for newer macOS version...").
# ---------------------------------------------------------------------------
if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    list(APPEND _talos_link_flags -Wl,-w)
endif()

# ---------------------------------------------------------------------------
# Warning discipline (strict)
# ---------------------------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    list(APPEND _talos_warning_flags

        # Baseline
        -Wall
        -Wextra
        -Wpedantic
        -Werror=pedantic

        # Control flow / correctness
        -Werror=return-type
        -Werror=uninitialized
        -Werror=implicit-fallthrough
        -Werror=misleading-indentation
        -Werror=switch
        -Werror=switch-enum
        -Werror=unreachable-code

        # Type safety
        -Werror=enum-conversion
        -Werror=sign-conversion
        -Werror=conversion
        -Wno-float-conversion
        -Werror=old-style-cast
        -Werror=cast-align
        -Werror=cast-qual
        -Werror=pointer-arith
        -Werror=zero-as-null-pointer-constant
        -Wno-double-promotion
        -Wno-sign-conversion

        # C++ object model
        -Werror=non-virtual-dtor
        -Werror=overloaded-virtual
        -Werror=delete-non-virtual-dtor
        -Werror=reorder
        -Werror=deprecated-copy
        -Werror=redundant-move
        -Werror=pessimizing-move

        # UB / memory
        -Werror=null-dereference
        -Werror=array-bounds
        -Werror=vla
        -Werror=alloca

        # Format / security
        -Wformat=2
        -Werror=format
        -Werror=format-security
        -Werror=format-nonliteral

        # Hygiene
        -Werror=undef
        -Werror=redundant-decls
        -Wno-shadow
        -Werror=extra-semi
        -Werror=missing-field-initializers
    )
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND _talos_warning_flags
        -Werror=suggest-override
        # GCC 15 reports false positives inside libc++ containers at -O3.
        # Keep the definite -Werror=uninitialized diagnostic enabled.
        -Wno-maybe-uninitialized
        # GCC 15 also reports null dereferences in its own ARM NEON load
        # intrinsics after inlining Eigen evaluators.
        -Wno-null-dereference
    )
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    list(APPEND _talos_warning_flags

        # Conversions (clang-specific)
        -Wno-implicit-int-conversion
        -Wno-implicit-float-conversion
        -Werror=bool-conversion
        -Werror=constant-conversion
        -Werror=literal-conversion
        -Werror=string-conversion
        -Werror=string-plus-int
        -Werror=assign-enum
        -Werror=enum-compare
        -Werror=enum-compare-switch

        # Move / lifetime / dangling
        -Werror=move
        -Werror=self-move
        -Werror=range-loop-analysis
        -Werror=range-loop-construct
        -Werror=return-stack-address
        -Werror=dangling
        -Werror=dangling-gsl

        # C++ object model (clang)
        -Werror=inconsistent-missing-override
        -Werror=delete-non-abstract-non-virtual-dtor
        -Werror=undefined-func-template
        -Werror=weak-vtables

        # Hygiene (clang)
        -Werror=header-hygiene
        -Werror=extra-semi-stmt
        -Wno-missing-prototypes

        # Static analysis
        -Werror=sometimes-uninitialized
        -Werror=unreachable-code-break
        -Werror=unreachable-code-return
        -Werror=tautological-overlap-compare
        -Werror=tautological-constant-compare
        -Werror=tautological-pointer-compare
        -Werror=null-pointer-arithmetic

        # Bounds / buffer discipline
        -Werror=unsafe-buffer-usage
    )
endif()

# =============================================================================
# Apply the default compiler and linker policy globally
#
# Strict defaults intentionally reach every target. Exceptional third-party or
# adapter targets must opt out explicitly through the silence whitelist.
# =============================================================================

add_compile_options(
    ${_talos_arch_flags}
    ${_talos_compile_flags}
    ${_talos_warning_flags}
)
add_link_options(${_talos_link_flags})
