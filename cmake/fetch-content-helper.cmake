# FetchContent helper: fetch dependencies with automatic local caching
#
# Usage:
#   # By version tag (GitHub)
#   fetch_dependency(NAME fmt REPO fmtlib/fmt VERSION 12.1.0)
#
#   # By version tag (GitLab)
#   fetch_dependency(NAME eigen3 REPO gitlab.com/libeigen/eigen VERSION 5.0.1)
#
#   # By commit hash
#   fetch_dependency(NAME fmt REPO fmtlib/fmt COMMIT abc123)
#
#   # By git (supports local repo)
#   fetch_dependency(NAME fmt GIT_REPOSITORY https://github.com/fmtlib/fmt.git GIT_TAG 12.1.0)
#
#   # Custom ZIP URL
#   fetch_dependency(NAME foo ZIP_URL https://... ZIP_NAME foo.zip)
#
# All downloaded files are cached to 3dparty/ for offline builds.

include(FetchContent)

# =============================================================================
# Private helpers
# =============================================================================

# Every fetched dependency is built as a unity build.
#
# A dependency is compiled once and then read forever: nobody edits it, so its
# per-translation-unit incremental granularity is worth nothing, while its
# translation unit *count* is paid in full on every cold build and every CI run.
# Merging them trades a granularity we do not use for wall time we do.
#
# This is set here rather than at the call sites because it is a property of
# "being a fetched dependency", not a property of any particular library. A
# dependency that cannot take it is a fact about that dependency, and belongs in
# an exception next to the fetch that needs it — not in a knob every call site
# has to remember to pass.
macro(_enable_unity_build_for_fetched_dependency)
    set(CMAKE_UNITY_BUILD ON)
    set(CMAKE_UNITY_BUILD_BATCH_SIZE 16)
endmacro()

function(_install_fetched_dependency NAME)
    FetchContent_GetProperties("${NAME}" SOURCE_DIR _source_dir)
    if(EXISTS "${_source_dir}/CMakeLists.txt")
        talos_install_fetched_targets_from_directory("${_source_dir}")
    endif()
endfunction()

function(_download_and_cache zip_url zip_name)
    set(local_zip "${CMAKE_CURRENT_SOURCE_DIR}/3dparty/${zip_name}")

    if(EXISTS "${local_zip}")
        # Check for corrupted zero-byte file
        file(SIZE "${local_zip}" file_size)
        if(file_size EQUAL 0)
            message(WARNING "Cached file ${local_zip} is corrupted (0 bytes), re-downloading...")
            file(REMOVE "${local_zip}")
        else()
            return()
        endif()
    endif()

    file(MAKE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/3dparty")

    message(STATUS "Downloading ${zip_name} to 3dparty/")
    file(DOWNLOAD "${zip_url}" "${local_zip}" SHOW_PROGRESS STATUS status LOG log)

    list(GET status 0 status_code)
    if(NOT status_code EQUAL 0)
        message(FATAL_ERROR "Failed to download ${zip_url}:\n${log}")
    endif()

    message(STATUS "Cached to: ${local_zip}")
endfunction()

function(_fetch_dependency_from_zip name zip_url zip_name)
    _enable_unity_build_for_fetched_dependency()
    _download_and_cache("${zip_url}" "${zip_name}")
    set(local_zip "${CMAKE_CURRENT_SOURCE_DIR}/3dparty/${zip_name}")
    message(STATUS "Using cached ${name}: ${local_zip}")
    set(_declare_args
        URL "${local_zip}"
        SYSTEM
    )
    if(ARGN)
        list(APPEND _declare_args PATCH_COMMAND ${ARGN})
    endif()
    FetchContent_Declare(${name} ${_declare_args})
    FetchContent_MakeAvailable(${name})
    _install_fetched_dependency("${name}")
endfunction()

function(_fetch_dependency_from_git name repo tag)
    _enable_unity_build_for_fetched_dependency()
    if(EXISTS "${repo}")
        message(STATUS "Using local git repo for ${name}: ${repo}")
    else()
        message(STATUS "Cloning ${name} from ${repo} (tag: ${tag})")
    endif()

    set(_declare_args
        GIT_REPOSITORY ${repo}
        GIT_TAG ${tag}
        GIT_SHALLOW TRUE
        GIT_PROGRESS TRUE
        GIT_SUBMODULES_RECURSE TRUE
        SYSTEM
    )
    if(ARGN)
        list(APPEND _declare_args PATCH_COMMAND ${ARGN})
    endif()
    FetchContent_Declare(${name} ${_declare_args})
    FetchContent_MakeAvailable(${name})
    _install_fetched_dependency("${name}")
endfunction()

function(_build_archive_url out_var repo ref)
    if(repo MATCHES "github.com/")
        set(${out_var} "https://${repo}/archive/${ref}.zip" PARENT_SCOPE)
    elseif(repo MATCHES "gitlab.com/")
        string(REGEX REPLACE ".*/([^/]+)/?$" "\\1" project_name "${repo}")
        string(REPLACE "/" "-" project_name_safe "${project_name}")
        set(${out_var} "https://${repo}/-/archive/${ref}/${project_name_safe}-${ref}.zip" PARENT_SCOPE)
    else()
        set(${out_var} "https://github.com/${repo}/archive/${ref}.zip" PARENT_SCOPE)
    endif()
endfunction()

# =============================================================================
# Public API
# =============================================================================

function(fetch_dependency)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "NAME;REPO;VERSION;COMMIT;GIT_REPOSITORY;GIT_TAG;ZIP_URL;ZIP_NAME"
        "PATCH_COMMAND")

    if(NOT ARG_NAME)
        message(FATAL_ERROR "fetch_dependency: NAME is required")
    endif()

    # Git mode
    if(ARG_GIT_REPOSITORY)
        if(NOT ARG_GIT_TAG)
            message(FATAL_ERROR "fetch_dependency: GIT_REPOSITORY requires GIT_TAG")
        endif()
        _fetch_dependency_from_git(
            "${ARG_NAME}" "${ARG_GIT_REPOSITORY}" "${ARG_GIT_TAG}" ${ARG_PATCH_COMMAND})
        return()
    endif()

    # ZIP mode: build filename and URL
    if(NOT ARG_ZIP_NAME)
        if(ARG_COMMIT)
            set(ARG_ZIP_NAME "${ARG_NAME}-${ARG_COMMIT}.zip")
        elseif(ARG_VERSION)
            string(REPLACE "v" "" _version_clean "${ARG_VERSION}")
            set(ARG_ZIP_NAME "${ARG_NAME}-${_version_clean}.zip")
        else()
            message(FATAL_ERROR "fetch_dependency: Must specify VERSION, COMMIT, GIT_REPOSITORY, or ZIP_URL")
        endif()
    endif()

    if(NOT ARG_ZIP_URL)
        if(NOT ARG_REPO)
            message(FATAL_ERROR "fetch_dependency: REPO required for archive download")
        endif()

        set(_ref "${ARG_COMMIT}")
        if(NOT _ref)
            set(_ref "${ARG_VERSION}")
        endif()

        _build_archive_url(ARG_ZIP_URL "${ARG_REPO}" "${_ref}")
    endif()

    _fetch_dependency_from_zip("${ARG_NAME}" "${ARG_ZIP_URL}" "${ARG_ZIP_NAME}" ${ARG_PATCH_COMMAND})
endfunction()
