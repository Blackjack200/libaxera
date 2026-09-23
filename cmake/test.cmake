# =============================================================================
# Test configuration
# =============================================================================

option(TALOS_BUILD_TESTING "Build tests" OFF)

if(NOT TALOS_BUILD_TESTING)
    return()
endif()

# googletest and benchmark are vendored rather than found. Both are FetchContent
# citizens by design, so this costs nothing in build complexity and removes the
# last reason for a build directory's contents to depend on what happens to be
# installed on the host. It is also what lets tests exist under --cross.
block()
    set(INSTALL_GTEST OFF)
    set(GTEST_HAS_ABSL OFF)
    set(BUILD_GMOCK OFF)
    fetch_dependency(NAME googletest
                     REPO google/googletest
                     VERSION v1.17.0)
endblock()

block()
    # benchmark's configure probes the toolchain ~20 times before it emits a
    # single target. Each probe is a nested configure+build; together they are
    # over half of this project's cold configure time. Every one of them is
    # answering a question we have already decided, so we answer it directly.
    #
    # The HAVE_CXX_FLAG_* group is read at exactly one place upstream: whether
    # add_cxx_compiler_flag() appends that flag to benchmark's own
    # CMAKE_CXX_FLAGS. We compile benchmark with silence_target_warnings(),
    # whose PRIVATE -Wno-everything lands after those flags and erases all of
    # them. So the probes compute a warning set that is dead before it is used;
    # OFF here states our policy ("do not add"), not a claim about the compiler.
    #
    # Two in the group are not warnings, and are named separately for that
    # reason:
    #   FSTRICT_ALIASING  codegen. clang and gcc both enable strict aliasing at
    #                     -O2 and above and nothing here passes
    #                     -fno-strict-aliasing, so the explicit flag is a no-op.
    #   COVERAGE          only reaches a compile line under
    #                     CMAKE_BUILD_TYPE=Coverage, which talos never emits.
    foreach(_benchmark_flag IN ITEMS
            WALL WEXTRA WSHADOW WFLOAT_EQUAL WOLD_STYLE_CAST WCONVERSION
            WFORMAT_2 WERROR WSUGGEST_OVERRIDE PEDANTIC PEDANTIC_ERRORS
            WSHORTEN_64_TO_32 WNO_DEPRECATED_DECLARATIONS WNO_DEPRECATED
            WSTRICT_ALIASING WTHREAD_SAFETY FSTRICT_ALIASING COVERAGE)
        set(HAVE_CXX_FLAG_${_benchmark_flag} OFF)
    endforeach()

    # cxx_feature_check() is a try_run, and documents predefinition as the way
    # to skip it. std::regex is mandated by the standard we compile against
    # (CMAKE_CXX_STANDARD 23), so this is a fact we already hold, not a guess.
    #
    # HAVE_STEADY_CLOCK and HAVE_PTHREAD_AFFINITY stay measured on purpose:
    # both genuinely differ across the toolchains we build for
    # (high_resolution_clock is steady under libc++ but not libstdc++;
    # pthread affinity exists on Linux but not Darwin), so hardcoding them
    # would be asserting something we would have to keep true by hand.
    set(HAVE_STD_REGEX ON)

    # benchmark's own suite pulls in a second googletest and adds minutes to a
    # cold configure; it proves nothing about this project.
    set(BENCHMARK_ENABLE_TESTING OFF)
    set(BENCHMARK_ENABLE_INSTALL OFF)
    set(BENCHMARK_ENABLE_DOXYGEN OFF)
    set(BENCHMARK_INSTALL_DOCS OFF)
    set(BENCHMARK_INSTALL_TOOLS OFF)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF)
    set(BENCHMARK_USE_BUNDLED_GTEST OFF)
    set(BENCHMARK_ENABLE_LIBPFM OFF)
    fetch_dependency(NAME benchmark
                     REPO google/benchmark
                     VERSION v1.9.5)
endblock()

foreach(_vendored_test_target IN ITEMS gtest gtest_main gmock gmock_main benchmark benchmark_main)
    if(TARGET ${_vendored_test_target})
        silence_target_warnings(${_vendored_test_target})
    endif()
endforeach()

enable_testing()
