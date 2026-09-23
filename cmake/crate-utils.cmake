# =============================================================================
# Crate utilities for Rust-style C++ project organization
# =============================================================================
#
# Usage:
#
#   crate(
#       NAME <name>
#       TYPE <SHARED|STATIC|INTERFACE|EXECUTABLE>
#
#       [DEPS <dep1> <dep2> ...]
#       [PRIVATE_DEPS <dep1> <dep2> ...]
#
#       [SOURCES <src1> <src2> ...]
#
#       [OPTIONS <opt1> <opt2> ...]
#       [LINK_OPTIONS <opt1> <opt2> ...]
#   )
#
# Crate model:
#
#   crate_dir/
#     CMakeLists.txt
#     src/
#       *.hpp / *.h / *.ipp / *.tpp     exported headers by convention
#       *.cpp / *.c / *.cu              sources
#       pch.hpp                         build-only
#     tests/
#       *_test.cpp                      automatically registered tests
#     benches/
#       *_bench.cpp                     automatically registered benchmarks
#     examples/
#       *.cpp / *.c / *.cu              automatically compiled examples
#
# Philosophy:
#
#   - src/ is the crate body.
#   - src/ headers are public by default.
#   - private implementation belongs in translation units, Pimpl, anonymous
#     namespaces, or other TU-local constructs.
#   - SOURCES is an override: if provided, source auto-scan is disabled.
#   - tests are always discovered from tests/*_test.cpp.
#   - benchmarks are always discovered from benches/*_bench.{cpp,c,cu}.
#   - examples are always discovered from examples/*.{cpp,c,cu}; each example
#     is compiled and installed as an executable linked against the crate so
#     that the build mechanically proves examples stay buildable.
#   - discovered tests and benchmarks are installed as executables too when
#     TALOS_BUILD_TESTING is enabled; their ctest entries remain build-tree
#     metadata and are not installed.
#   - executable crates install directly to <prefix>.
#   - shared crate libraries install to <prefix>/lib.
#   - runtime targets created by fetch_dependency are installed automatically.
#   - find_package targets and host/system libraries are never installation
#     artifacts.
#   - headers and static libraries are not installation artifacts.
#   - compiler/linker options are local escape hatches only.
#   - dependency visibility is the only visibility exposed in the crate API.
#
# =============================================================================

include_guard(GLOBAL)

# =============================================================================
# Internal helpers
# =============================================================================

function(talos_install_runtime_target TARGET_NAME)
    if(NOT TARGET "${TARGET_NAME}")
        message(FATAL_ERROR
            "talos_install_runtime_target(${TARGET_NAME}): target does not exist"
        )
    endif()

    get_target_property(_target_imported "${TARGET_NAME}" IMPORTED)
    if(_target_imported)
        message(FATAL_ERROR
            "talos_install_runtime_target(${TARGET_NAME}): imported runtimes "
            "must declare their concrete artifacts explicitly"
        )
    endif()

    get_target_property(_target_type "${TARGET_NAME}" TYPE)

    if(_target_type STREQUAL "EXECUTABLE")
        if(APPLE)
            set(_install_rpath "@loader_path/lib")
        else()
            set(_install_rpath "$ORIGIN/lib")
        endif()

        set_target_properties("${TARGET_NAME}" PROPERTIES
            INSTALL_RPATH "${_install_rpath}"
        )

        install(TARGETS "${TARGET_NAME}"
            RUNTIME DESTINATION "."
            COMPONENT TalosRuntime
        )
    elseif(_target_type STREQUAL "SHARED_LIBRARY")
        if(APPLE)
            set(_install_rpath "@loader_path")
        else()
            set(_install_rpath "$ORIGIN")
        endif()

        set_target_properties("${TARGET_NAME}" PROPERTIES
            INSTALL_RPATH "${_install_rpath}"
        )

        install(TARGETS "${TARGET_NAME}"
            LIBRARY DESTINATION lib
                COMPONENT TalosRuntime
                NAMELINK_COMPONENT TalosDevelopment
            RUNTIME DESTINATION lib
                COMPONENT TalosRuntime
        )
    else()
        message(FATAL_ERROR
            "talos_install_runtime_target(${TARGET_NAME}): expected an "
            "EXECUTABLE or SHARED_LIBRARY target, got ${_target_type}"
        )
    endif()

    if(NOT TARGET talos_install_artifacts)
        add_custom_target(talos_install_artifacts)
    endif()
    add_dependencies(talos_install_artifacts "${TARGET_NAME}")
endfunction()

function(_talos_install_fetched_build_target TARGET_NAME TARGET_TYPE)
    if(TARGET_TYPE STREQUAL "EXECUTABLE")
        if(APPLE)
            set(_install_rpath "@loader_path/lib")
        else()
            set(_install_rpath "$ORIGIN/lib")
        endif()
        set(_destination ".")
    else()
        if(APPLE)
            set(_install_rpath "@loader_path")
        else()
            set(_install_rpath "$ORIGIN")
        endif()
        set(_destination lib)
    endif()

    set(_runtime_artifacts "$<TARGET_FILE:${TARGET_NAME}>")
    get_target_property(_target_soversion "${TARGET_NAME}" SOVERSION)
    if(TARGET_TYPE STREQUAL "SHARED_LIBRARY"
        AND _target_soversion
        AND NOT _target_soversion STREQUAL "_target_soversion-NOTFOUND")
        list(APPEND _runtime_artifacts "$<TARGET_SONAME_FILE:${TARGET_NAME}>")
    endif()

    set_target_properties("${TARGET_NAME}" PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "${_install_rpath}"
    )

    if(TARGET_TYPE STREQUAL "EXECUTABLE")
        install(PROGRAMS ${_runtime_artifacts}
            DESTINATION "${_destination}"
            COMPONENT TalosRuntime
        )
    else()
        install(FILES ${_runtime_artifacts}
            DESTINATION "${_destination}"
            COMPONENT TalosRuntime
        )
    endif()

    if(NOT TARGET talos_install_artifacts)
        add_custom_target(talos_install_artifacts)
    endif()
    add_dependencies(talos_install_artifacts "${TARGET_NAME}")
endfunction()

function(_talos_collect_build_targets OUT_VAR DIRECTORY_PATH)
    get_property(_build_targets
        DIRECTORY "${DIRECTORY_PATH}" PROPERTY BUILDSYSTEM_TARGETS)
    get_property(_subdirectories
        DIRECTORY "${DIRECTORY_PATH}" PROPERTY SUBDIRECTORIES)

    foreach(_subdirectory IN LISTS _subdirectories)
        _talos_collect_build_targets(_subdirectory_build_targets "${_subdirectory}")
        list(APPEND _build_targets ${_subdirectory_build_targets})
    endforeach()

    if(_build_targets)
        list(REMOVE_DUPLICATES _build_targets)
    endif()

    set(${OUT_VAR} "${_build_targets}" PARENT_SCOPE)
endfunction()

function(_talos_imported_location OUT_VAR TARGET_NAME)
    get_target_property(_location "${TARGET_NAME}" IMPORTED_LOCATION)
    if(_location AND NOT _location STREQUAL "_location-NOTFOUND")
        set(${OUT_VAR} "${_location}" PARENT_SCOPE)
        return()
    endif()

    get_target_property(_configurations "${TARGET_NAME}" IMPORTED_CONFIGURATIONS)
    foreach(_configuration IN LISTS _configurations)
        string(TOUPPER "${_configuration}" _configuration_upper)
        get_target_property(
            _location
            "${TARGET_NAME}"
            "IMPORTED_LOCATION_${_configuration_upper}"
        )
        if(_location AND NOT _location STREQUAL "_location-NOTFOUND")
            set(${OUT_VAR} "${_location}" PARENT_SCOPE)
            return()
        endif()
    endforeach()

    message(FATAL_ERROR
        "fetched runtime target ${TARGET_NAME} has no imported location"
    )
endfunction()

function(_talos_install_fetched_imported_target TARGET_NAME TARGET_TYPE)
    _talos_imported_location(_location "${TARGET_NAME}")
    get_filename_component(_real_location "${_location}" REALPATH)
    set(_runtime_artifacts "${_location}" "${_real_location}")
    list(REMOVE_DUPLICATES _runtime_artifacts)

    if(TARGET_TYPE STREQUAL "EXECUTABLE")
        install(PROGRAMS ${_runtime_artifacts}
            DESTINATION "."
            COMPONENT TalosRuntime
        )
    else()
        install(FILES ${_runtime_artifacts}
            DESTINATION lib
            COMPONENT TalosRuntime
        )
    endif()
endfunction()

function(talos_install_fetched_target TARGET_NAME)
    if(NOT TARGET "${TARGET_NAME}")
        message(FATAL_ERROR
            "talos_install_fetched_target(${TARGET_NAME}): target does not exist"
        )
    endif()

    get_target_property(_type "${TARGET_NAME}" TYPE)
    if(NOT _type MATCHES "^(EXECUTABLE|SHARED_LIBRARY|MODULE_LIBRARY)$")
        return()
    endif()

    get_property(_installed_targets GLOBAL PROPERTY TALOS_INSTALLED_FETCHED_TARGETS)
    if(TARGET_NAME IN_LIST _installed_targets)
        return()
    endif()
    set_property(GLOBAL APPEND PROPERTY
        TALOS_INSTALLED_FETCHED_TARGETS "${TARGET_NAME}")

    get_target_property(_imported "${TARGET_NAME}" IMPORTED)
    if(_imported)
        _talos_install_fetched_imported_target("${TARGET_NAME}" "${_type}")
    else()
        _talos_install_fetched_build_target("${TARGET_NAME}" "${_type}")
    endif()
endfunction()

function(talos_install_fetched_targets_from_directory DIRECTORY_PATH)
    _talos_collect_build_targets(_targets "${DIRECTORY_PATH}")
    foreach(_target IN LISTS _targets)
        talos_install_fetched_target("${_target}")
    endforeach()
endfunction()

function(_crate_normalize_paths OUT_VAR)
    set(_result)

    foreach(_path IN LISTS ARGN)
        if(IS_ABSOLUTE "${_path}")
            list(APPEND _result "${_path}")
        else()
            list(APPEND _result "${CMAKE_CURRENT_SOURCE_DIR}/${_path}")
        endif()
    endforeach()

    if(_result)
        list(REMOVE_DUPLICATES _result)
    endif()

    set(${OUT_VAR} "${_result}" PARENT_SCOPE)
endfunction()

function(_crate_discover_sources OUT_VAR SRC_DIR)
    file(GLOB_RECURSE _cpp_sources
        CONFIGURE_DEPENDS
        "${SRC_DIR}/*.cpp"
    )

    file(GLOB_RECURSE _c_sources
        CONFIGURE_DEPENDS
        "${SRC_DIR}/*.c"
    )

    file(GLOB_RECURSE _cu_sources
        CONFIGURE_DEPENDS
        "${SRC_DIR}/*.cu"
    )

    set(_sources
        ${_cpp_sources}
        ${_c_sources}
        ${_cu_sources}
    )

    if(_sources)
        list(REMOVE_DUPLICATES _sources)
    endif()

    set(${OUT_VAR} "${_sources}" PARENT_SCOPE)
endfunction()

function(_crate_discover_headers OUT_VAR SRC_DIR)
    file(GLOB_RECURSE _headers
        CONFIGURE_DEPENDS
        "${SRC_DIR}/*.h"
        "${SRC_DIR}/*.hh"
        "${SRC_DIR}/*.hpp"
        "${SRC_DIR}/*.hxx"
        "${SRC_DIR}/*.ipp"
        "${SRC_DIR}/*.inl"
        "${SRC_DIR}/*.tpp"
    )

    set(_result)

    foreach(_header IN LISTS _headers)
        if(_header MATCHES "/pch\\.hpp$")
            continue()
        endif()

        list(APPEND _result "${_header}")
    endforeach()

    if(_result)
        list(REMOVE_DUPLICATES _result)
    endif()

    set(${OUT_VAR} "${_result}" PARENT_SCOPE)
endfunction()

function(_crate_validate_existing_files CRATE_NAME KIND)
    foreach(_file IN LISTS ARGN)
        if(NOT EXISTS "${_file}")
            message(FATAL_ERROR
                "crate(${CRATE_NAME}): ${KIND} file does not exist: ${_file}"
            )
        endif()
    endforeach()
endfunction()

function(_crate_add_pch_if_present TARGET_NAME SRC_DIR)
    if(NOT COMMAND target_precompile_headers)
        return()
    endif()

    set(_pch_file "${SRC_DIR}/pch.hpp")

    if(EXISTS "${_pch_file}")
        target_precompile_headers("${TARGET_NAME}" PRIVATE "${_pch_file}")
    endif()
endfunction()

function(_crate_testing_enabled OUT_VAR)
    if(DEFINED TALOS_BUILD_TESTING)
        set(${OUT_VAR} "${TALOS_BUILD_TESTING}" PARENT_SCOPE)
    elseif(DEFINED BUILD_TESTING)
        set(${OUT_VAR} "${BUILD_TESTING}" PARENT_SCOPE)
    else()
        set(${OUT_VAR} OFF PARENT_SCOPE)
    endif()
endfunction()

# =============================================================================
# Public API
# =============================================================================

function(crate)
    cmake_parse_arguments(
        PARSE_ARGV 0
        ARG
        ""
        "NAME;TYPE"
        "DEPS;PRIVATE_DEPS;SOURCES;OPTIONS;LINK_OPTIONS"
    )

    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "crate(): unknown arguments: ${ARG_UNPARSED_ARGUMENTS}"
        )
    endif()

    if(NOT ARG_NAME)
        message(FATAL_ERROR "crate(): NAME is required")
    endif()

    if(NOT ARG_TYPE)
        message(FATAL_ERROR
            "crate(${ARG_NAME}): TYPE is required (SHARED|STATIC|INTERFACE|EXECUTABLE)"
        )
    endif()

    if(NOT ARG_TYPE STREQUAL "SHARED"
       AND NOT ARG_TYPE STREQUAL "STATIC"
       AND NOT ARG_TYPE STREQUAL "INTERFACE"
       AND NOT ARG_TYPE STREQUAL "EXECUTABLE")
        message(FATAL_ERROR
            "crate(${ARG_NAME}): invalid TYPE '${ARG_TYPE}'"
        )
    endif()

    if(TARGET "${ARG_NAME}")
        message(FATAL_ERROR
            "crate(${ARG_NAME}): target already exists"
        )
    endif()

    set(CRATE_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

    # -------------------------------------------------------------------------
    # Sources / headers
    # -------------------------------------------------------------------------

    if(ARG_SOURCES)
        _crate_normalize_paths(CRATE_SOURCES ${ARG_SOURCES})
    else()
        _crate_discover_sources(CRATE_SOURCES "${CRATE_SRC_DIR}")
    endif()

    _crate_discover_headers(CRATE_HEADERS "${CRATE_SRC_DIR}")

    if(CRATE_SOURCES)
        _crate_validate_existing_files("${ARG_NAME}" "source" ${CRATE_SOURCES})
    endif()

    if(CRATE_HEADERS)
        _crate_validate_existing_files("${ARG_NAME}" "header" ${CRATE_HEADERS})
    endif()

    # -------------------------------------------------------------------------
    # Target creation
    # -------------------------------------------------------------------------

    if(ARG_TYPE STREQUAL "INTERFACE")
        add_library("${ARG_NAME}" INTERFACE)

        target_include_directories("${ARG_NAME}" INTERFACE
            "$<BUILD_INTERFACE:${CRATE_SRC_DIR}>"
            "$<INSTALL_INTERFACE:include>"
        )

    elseif(ARG_TYPE STREQUAL "EXECUTABLE")
        if(NOT CRATE_SOURCES)
            message(FATAL_ERROR
                "crate(${ARG_NAME}): no source files found in src/"
            )
        endif()

        add_executable("${ARG_NAME}" ${CRATE_SOURCES})

        target_include_directories("${ARG_NAME}" PRIVATE
            "$<BUILD_INTERFACE:${CRATE_SRC_DIR}>"
        )

    else()
        if(NOT CRATE_SOURCES)
            message(FATAL_ERROR
                "crate(${ARG_NAME}): no source files found in src/"
            )
        endif()

        add_library("${ARG_NAME}" "${ARG_TYPE}" ${CRATE_SOURCES})

        target_include_directories("${ARG_NAME}" PUBLIC
            "$<BUILD_INTERFACE:${CRATE_SRC_DIR}>"
            "$<INSTALL_INTERFACE:include>"
        )
    endif()

    # Headers are attached for IDE/build graph visibility only.
    # Header visibility is semantic: every src/ header is public by convention.
    if(CRATE_HEADERS AND NOT ARG_TYPE STREQUAL "INTERFACE")
        target_sources("${ARG_NAME}" PRIVATE ${CRATE_HEADERS})
    endif()

    # -------------------------------------------------------------------------
    # Dependencies
    # -------------------------------------------------------------------------

    if(ARG_TYPE STREQUAL "INTERFACE")
        if(ARG_PRIVATE_DEPS)
            message(FATAL_ERROR
                "crate(${ARG_NAME}): INTERFACE crate cannot have PRIVATE_DEPS"
            )
        endif()

        if(ARG_DEPS)
            target_link_libraries("${ARG_NAME}" INTERFACE ${ARG_DEPS})
        endif()

    elseif(ARG_TYPE STREQUAL "EXECUTABLE")
        if(ARG_DEPS OR ARG_PRIVATE_DEPS)
            target_link_libraries("${ARG_NAME}" PRIVATE
                ${ARG_DEPS}
                ${ARG_PRIVATE_DEPS}
            )
        endif()

    else()
        if(ARG_DEPS)
            target_link_libraries("${ARG_NAME}" PUBLIC ${ARG_DEPS})
        endif()

        if(ARG_PRIVATE_DEPS)
            target_link_libraries("${ARG_NAME}" PRIVATE ${ARG_PRIVATE_DEPS})
        endif()
    endif()

    # -------------------------------------------------------------------------
    # Local escape hatches
    # -------------------------------------------------------------------------

    if(ARG_OPTIONS)
        if(ARG_TYPE STREQUAL "INTERFACE")
            target_compile_options("${ARG_NAME}" INTERFACE ${ARG_OPTIONS})
        else()
            target_compile_options("${ARG_NAME}" PRIVATE ${ARG_OPTIONS})
        endif()
    endif()

    if(ARG_LINK_OPTIONS)
        if(ARG_TYPE STREQUAL "INTERFACE")
            target_link_options("${ARG_NAME}" INTERFACE ${ARG_LINK_OPTIONS})
        else()
            target_link_options("${ARG_NAME}" PRIVATE ${ARG_LINK_OPTIONS})
        endif()
    endif()

    # -------------------------------------------------------------------------
    # PCH
    # -------------------------------------------------------------------------

    if(NOT ARG_TYPE STREQUAL "INTERFACE")
        _crate_add_pch_if_present("${ARG_NAME}" "${CRATE_SRC_DIR}")
    endif()

    # -------------------------------------------------------------------------
    # Install
    # -------------------------------------------------------------------------

    if(ARG_TYPE STREQUAL "EXECUTABLE" OR ARG_TYPE STREQUAL "SHARED")
        talos_install_runtime_target("${ARG_NAME}")
    endif()

    # -------------------------------------------------------------------------
    # Tests
    # -------------------------------------------------------------------------

    if(NOT ARG_TYPE STREQUAL "EXECUTABLE")
        _crate_add_tests("${ARG_NAME}" "${ARG_OPTIONS}")
        _crate_add_benches("${ARG_NAME}" "${ARG_OPTIONS}")
        _crate_add_examples("${ARG_NAME}" "${ARG_OPTIONS}")
    endif()
endfunction()

# =============================================================================
# Private helper: tests
# =============================================================================
#
# Every ctest entry carries a LABELS property so consumers select by kind
# rather than by matching the target name. The corresponding executable is
# also an install artifact. `talos test` runs `-LE bench`,
# `talos bench` runs `-L bench`; a name regex would eventually misfile
# something like `benchmark_utils_test`.
#
# TIMEOUT turns a genuine hang into a failure instead of a stall. The values
# are deliberately far above observed runtimes — they are a deadlock backstop,
# not a performance budget:
#   - tests:  whole suite runs in ~1s, slowest single test 0.35s.
#   - benches: manifold_bench (18 cases x 30 repetitions) takes ~384s alone;
#              every other bench is under 20s.

set(TALOS_TEST_TIMEOUT_SECONDS 120)
set(TALOS_BENCH_TIMEOUT_SECONDS 120)

function(_crate_add_tests CRATE_NAME CRATE_OPTIONS)
    _crate_testing_enabled(_testing_enabled)

    if(NOT _testing_enabled)
        return()
    endif()

    set(_tests_dir "${CMAKE_CURRENT_SOURCE_DIR}/tests")

    if(NOT EXISTS "${_tests_dir}")
        return()
    endif()

    file(GLOB _test_files
        CONFIGURE_DEPENDS
        "${_tests_dir}/*_test.cpp"
    )

    if(NOT _test_files)
        return()
    endif()

    if(NOT TARGET GTest::gtest_main)
        message(FATAL_ERROR
            "crate(${CRATE_NAME}): tests found in ${_tests_dir}, "
            "but GTest::gtest_main is unavailable"
        )
    endif()

    find_package(Threads REQUIRED)

    foreach(_test_file IN LISTS _test_files)
        get_filename_component(_test_stem "${_test_file}" NAME_WE)

        set(_test_target "${CRATE_NAME}_${_test_stem}")

        _crate_create_test(
            "${_test_target}"
            "${_test_target}"
            "${_test_file}"
            "${CRATE_NAME}"
            "${CRATE_OPTIONS}"
        )
    endforeach()
endfunction()

function(_crate_create_test TEST_TARGET TEST_NAME TEST_FILE CRATE_NAME CRATE_OPTIONS)
    if(TARGET "${TEST_TARGET}")
        message(FATAL_ERROR
            "crate(${CRATE_NAME}): duplicate test target: ${TEST_TARGET}"
        )
    endif()
    add_executable("${TEST_TARGET}" "${TEST_FILE}")

    if(CRATE_OPTIONS)
        target_compile_options("${TEST_TARGET}" PRIVATE ${CRATE_OPTIONS})
    endif()

    target_link_libraries("${TEST_TARGET}" PRIVATE
        GTest::gtest_main
        Threads::Threads
        "${CRATE_NAME}"
    )

    add_test(
        NAME "${TEST_NAME}"
        COMMAND "${TEST_TARGET}"
    )

    # Test executables are first-class install artifacts as well as ctest
    # entries.  The install is intentionally tied to the target here, so the
    # normal `talos install` dependency sweep builds every discovered test.
    talos_install_runtime_target("${TEST_TARGET}")

    set_tests_properties("${TEST_NAME}" PROPERTIES
        LABELS test
        TIMEOUT ${TALOS_TEST_TIMEOUT_SECONDS}
    )
endfunction()

# =============================================================================
# Private helper: benches
# =============================================================================

function(_crate_add_benches CRATE_NAME CRATE_OPTIONS)
    _crate_testing_enabled(_testing_enabled)

    if(NOT _testing_enabled)
        return()
    endif()

    set(_benches_dir "${CMAKE_CURRENT_SOURCE_DIR}/benches")

    if(NOT EXISTS "${_benches_dir}")
        return()
    endif()

    file(GLOB _bench_files
        CONFIGURE_DEPENDS
        "${_benches_dir}/*_bench.cpp"
        "${_benches_dir}/*_bench.c"
        "${_benches_dir}/*_bench.cu"
    )

    if(NOT _bench_files)
        return()
    endif()

    if(NOT TARGET benchmark::benchmark_main)
        message(FATAL_ERROR
            "crate(${CRATE_NAME}): benchmarks found in ${_benches_dir}, "
            "but benchmark::benchmark_main is unavailable"
        )
    endif()

    foreach(_bench_file IN LISTS _bench_files)
        get_filename_component(_bench_stem "${_bench_file}" NAME_WE)

        set(_bench_target "${CRATE_NAME}_${_bench_stem}")

        _crate_create_bench(
            "${_bench_target}"
            "${_bench_target}"
            "${_bench_file}"
            "${CRATE_NAME}"
            "${CRATE_OPTIONS}"
        )
    endforeach()
endfunction()

function(_crate_create_bench BENCH_TARGET BENCH_NAME BENCH_FILE CRATE_NAME CRATE_OPTIONS)
    if(TARGET "${BENCH_TARGET}")
        message(FATAL_ERROR
            "crate(${CRATE_NAME}): duplicate benchmark target: ${BENCH_TARGET}"
        )
    endif()
    add_executable("${BENCH_TARGET}" "${BENCH_FILE}")

    if(CRATE_OPTIONS)
        target_compile_options("${BENCH_TARGET}" PRIVATE ${CRATE_OPTIONS})
    endif()

    target_link_libraries("${BENCH_TARGET}" PRIVATE
        benchmark::benchmark_main
        "${CRATE_NAME}"
    )

    add_test(
        NAME "${BENCH_NAME}"
        COMMAND "${BENCH_TARGET}"
    )

    # Benchmarks are deployable executables too: install them alongside the
    # rest of the runtime targets when testing is enabled.
    talos_install_runtime_target("${BENCH_TARGET}")

    # RUN_SERIAL as well as `talos bench --parallel 1`: benchmarks saturate the
    # CPU, so anything running alongside them is measured as contention rather
    # than as code. This keeps the numbers honest even under a bare `ctest`.
    set_tests_properties("${BENCH_NAME}" PROPERTIES
        LABELS bench
        TIMEOUT ${TALOS_BENCH_TIMEOUT_SECONDS}
        RUN_SERIAL TRUE
    )
endfunction()

# =============================================================================
# Private helper: examples
# =============================================================================
#
# Examples are demonstration executables, not tests. They are compiled and
# installed (so that example code cannot silently rot and can be deployed),
# but never registered with ctest. Each file in examples/*.{cpp,c,cu} becomes
# an executable target named
# ${CRATE_NAME}_${stem} linked against the crate itself.

function(_crate_add_examples CRATE_NAME CRATE_OPTIONS)
    set(_examples_dir "${CMAKE_CURRENT_SOURCE_DIR}/examples")

    if(NOT EXISTS "${_examples_dir}")
        return()
    endif()

    file(GLOB _example_files
        CONFIGURE_DEPENDS
        "${_examples_dir}/*.cpp"
        "${_examples_dir}/*.c"
        "${_examples_dir}/*.cu"
    )

    if(NOT _example_files)
        return()
    endif()

    foreach(_example_file IN LISTS _example_files)
        get_filename_component(_example_stem "${_example_file}" NAME_WE)

        set(_example_target "${CRATE_NAME}_${_example_stem}")

        if(TARGET "${_example_target}")
            message(FATAL_ERROR
                "crate(${CRATE_NAME}): duplicate example target: ${_example_target}"
            )
        endif()

        add_executable("${_example_target}" "${_example_file}")

        if(CRATE_OPTIONS)
            target_compile_options("${_example_target}" PRIVATE ${CRATE_OPTIONS})
        endif()

        target_link_libraries("${_example_target}" PRIVATE
            "${CRATE_NAME}"
        )

        # Examples are executable targets generated by the crate model, so
        # they must participate in the same build/install sweep as an explicit
        # executable crate.
        talos_install_runtime_target("${_example_target}")
    endforeach()
endfunction()

# =============================================================================
# Helper: add PCH manually
# =============================================================================

function(crate_add_pch TARGET_NAME)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "PCH_FILE" "")

    if(NOT ARG_PCH_FILE)
        set(ARG_PCH_FILE "${CMAKE_CURRENT_SOURCE_DIR}/src/pch.hpp")
    endif()

    if(EXISTS "${ARG_PCH_FILE}")
        target_precompile_headers("${TARGET_NAME}" PRIVATE "${ARG_PCH_FILE}")
    else()
        message(DEBUG "PCH file not found: ${ARG_PCH_FILE}")
    endif()
endfunction()

# =============================================================================
# Helper: silence warnings for third-party targets
# =============================================================================

function(crate_silence_warnings TARGET_NAME)
    if(MSVC)
        target_compile_options("${TARGET_NAME}" PRIVATE
            /W0
            /wd4100
            /wd4201
        )
    else()
        target_compile_options("${TARGET_NAME}" PRIVATE
            -Wno-unused-parameter
            -Wno-sign-compare
            -Wno-unused-variable
            -Wno-unused-but-set-variable
            -Wno-return-type-c-linkage
        )
    endif()
endfunction()
