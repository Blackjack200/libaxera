# aarch64-linux-gnu-clang.cmake
#
# Host macOS:
#   clang/clang++, ld.lld, llvm-ar, llvm-ranlib, llvm-nm, ...
#
# Target sysroot:
#   Linux headers, crt objects, libc, libgcc/libstdc++, target .so/.a,
#   CMake package metadata and pkg-config metadata.
#
# No executable from the target sysroot is ever used as a host build tool.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

# Compiler detection should only prove that the compiler can produce target
# object/archive files. It must not require a runnable target executable.
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

# ------------------------------------------------------------------------------
# Inputs propagated into try_compile() sub-configures
# ------------------------------------------------------------------------------

list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
    TALOS_SYSROOT
    TALOS_LLVM_ROOT
    TALOS_LLD_ROOT
    TALOS_TARGET_TRIPLE
    TALOS_GNU_TRIPLE
    TALOS_TARGET_GCC_INSTALL_DIR
)

set(TALOS_SYSROOT "$ENV{TALOS_SYSROOT}" CACHE PATH
    "Copied target Linux rootfs used as sysroot")

set(TALOS_LLVM_ROOT "$ENV{TALOS_LLVM_ROOT}" CACHE PATH
    "Host LLVM installation root")

set(TALOS_LLD_ROOT "$ENV{TALOS_LLD_ROOT}" CACHE PATH
    "Host LLD installation root")

# The copied target rootfs uses Debian/Ubuntu multiarch paths such as:
#   /usr/lib/aarch64-linux-gnu
#   /usr/lib/gcc/aarch64-linux-gnu/<version>
#
# Force these values so an old build tree containing
# aarch64-unknown-linux-gnu cannot leak into try_compile().
set(TALOS_TARGET_TRIPLE "aarch64-linux-gnu" CACHE STRING
    "Clang target triple" FORCE)

set(TALOS_GNU_TRIPLE "aarch64-linux-gnu" CACHE STRING
    "GNU/Debian multiarch tuple used inside the target sysroot" FORCE)

set(TALOS_TARGET_GCC_INSTALL_DIR "" CACHE PATH
    "GCC installation DATA directory inside target sysroot")

if(NOT TALOS_SYSROOT)
    message(FATAL_ERROR
        "TALOS_SYSROOT is not set.\n"
        "Example:\n"
        "  export TALOS_SYSROOT=/Users/blackjack/sysroots/ax650n")
endif()

if(NOT IS_DIRECTORY "${TALOS_SYSROOT}")
    message(FATAL_ERROR
        "TALOS_SYSROOT does not exist: ${TALOS_SYSROOT}")
endif()

get_filename_component(TALOS_SYSROOT "${TALOS_SYSROOT}" REALPATH)
set(CMAKE_SYSROOT "${TALOS_SYSROOT}")

set(CMAKE_LIBRARY_ARCHITECTURE "${TALOS_GNU_TRIPLE}"
    CACHE STRING "Target library architecture" FORCE)

# ------------------------------------------------------------------------------
# Resolve HOST LLVM tools
#
# Use unique variables for every tool. Do not reuse one find_program result
# variable: CMAKE_AR and CMAKE_RANLIB must never alias.
# ------------------------------------------------------------------------------

if(NOT TALOS_LLVM_ROOT)
    if(EXISTS "/opt/homebrew/opt/llvm/bin/clang")
        set(TALOS_LLVM_ROOT "/opt/homebrew/opt/llvm")
    elseif(EXISTS "/usr/local/opt/llvm/bin/clang")
        set(TALOS_LLVM_ROOT "/usr/local/opt/llvm")
    else()
        message(FATAL_ERROR
            "TALOS_LLVM_ROOT is not set and Homebrew LLVM was not found.\n"
            "Example:\n"
            "  export TALOS_LLVM_ROOT=\"$(brew --prefix llvm)\"")
    endif()
endif()

get_filename_component(TALOS_LLVM_ROOT "${TALOS_LLVM_ROOT}" REALPATH)

set(TALOS_CLANG          "${TALOS_LLVM_ROOT}/bin/clang")
set(TALOS_CLANGXX        "${TALOS_LLVM_ROOT}/bin/clang++")
set(TALOS_LLVM_AR        "${TALOS_LLVM_ROOT}/bin/llvm-ar")
set(TALOS_LLVM_RANLIB    "${TALOS_LLVM_ROOT}/bin/llvm-ranlib")
set(TALOS_LLVM_NM        "${TALOS_LLVM_ROOT}/bin/llvm-nm")
set(TALOS_LLVM_STRIP     "${TALOS_LLVM_ROOT}/bin/llvm-strip")
set(TALOS_LLVM_OBJCOPY   "${TALOS_LLVM_ROOT}/bin/llvm-objcopy")
set(TALOS_LLVM_OBJDUMP   "${TALOS_LLVM_ROOT}/bin/llvm-objdump")
set(TALOS_LLVM_READELF   "${TALOS_LLVM_ROOT}/bin/llvm-readelf")

foreach(_pair IN ITEMS
    "clang;${TALOS_CLANG}"
    "clang++;${TALOS_CLANGXX}"
    "llvm-ar;${TALOS_LLVM_AR}"
    "llvm-ranlib;${TALOS_LLVM_RANLIB}"
    "llvm-nm;${TALOS_LLVM_NM}"
    "llvm-strip;${TALOS_LLVM_STRIP}"
    "llvm-objcopy;${TALOS_LLVM_OBJCOPY}"
    "llvm-objdump;${TALOS_LLVM_OBJDUMP}"
    "llvm-readelf;${TALOS_LLVM_READELF}")
    list(GET _pair 0 _name)
    list(GET _pair 1 _path)
    if(NOT EXISTS "${_path}")
        message(FATAL_ERROR
            "Required host LLVM tool not found: ${_name}\n"
            "Expected: ${_path}")
    endif()
endforeach()

# ------------------------------------------------------------------------------
# Resolve HOST ld.lld separately
#
# Homebrew llvm and lld are separate formulae.
# ------------------------------------------------------------------------------

if(NOT TALOS_LLD_ROOT)
    if(EXISTS "/opt/homebrew/opt/lld/bin/ld.lld")
        set(TALOS_LLD_ROOT "/opt/homebrew/opt/lld")
    elseif(EXISTS "/usr/local/opt/lld/bin/ld.lld")
        set(TALOS_LLD_ROOT "/usr/local/opt/lld")
    else()
        message(FATAL_ERROR
            "Host ld.lld was not found.\n"
            "Install/configure it with:\n"
            "  brew install lld\n"
            "  export TALOS_LLD_ROOT=\"$(brew --prefix lld)\"")
    endif()
endif()

# IMPORTANT: do NOT REALPATH TALOS_LLD_ROOT or TALOS_LD_LLD.
# Homebrew's ld.lld may be a symlink to the generic `lld` binary, and the
# executable name `ld.lld` selects the ELF/Unix driver.
set(TALOS_LD_LLD "${TALOS_LLD_ROOT}/bin/ld.lld")

if(NOT EXISTS "${TALOS_LD_LLD}")
    message(FATAL_ERROR
        "Required host LLD tool not found: ${TALOS_LD_LLD}")
endif()

# ------------------------------------------------------------------------------
# CMake compiler / archive tools
# ------------------------------------------------------------------------------

set(CMAKE_C_COMPILER "${TALOS_CLANG}"
    CACHE FILEPATH "Host clang" FORCE)

set(CMAKE_CXX_COMPILER "${TALOS_CLANGXX}"
    CACHE FILEPATH "Host clang++" FORCE)

set(CMAKE_C_COMPILER_TARGET "${TALOS_TARGET_TRIPLE}")
set(CMAKE_CXX_COMPILER_TARGET "${TALOS_TARGET_TRIPLE}")

# Generic archive tools.
set(CMAKE_AR "${TALOS_LLVM_AR}" CACHE FILEPATH "" FORCE)
set(CMAKE_RANLIB "${TALOS_LLVM_RANLIB}" CACHE FILEPATH "" FORCE)

# Compiler-specific archive tools too. These matter for some CMake feature
# paths (including LTO/IPO handling).
set(CMAKE_C_COMPILER_AR "${TALOS_LLVM_AR}" CACHE FILEPATH "" FORCE)
set(CMAKE_C_COMPILER_RANLIB "${TALOS_LLVM_RANLIB}" CACHE FILEPATH "" FORCE)
set(CMAKE_CXX_COMPILER_AR "${TALOS_LLVM_AR}" CACHE FILEPATH "" FORCE)
set(CMAKE_CXX_COMPILER_RANLIB "${TALOS_LLVM_RANLIB}" CACHE FILEPATH "" FORCE)

set(CMAKE_NM "${TALOS_LLVM_NM}" CACHE FILEPATH "" FORCE)
set(CMAKE_STRIP "${TALOS_LLVM_STRIP}" CACHE FILEPATH "" FORCE)
set(CMAKE_OBJCOPY "${TALOS_LLVM_OBJCOPY}" CACHE FILEPATH "" FORCE)
set(CMAKE_OBJDUMP "${TALOS_LLVM_OBJDUMP}" CACHE FILEPATH "" FORCE)
set(CMAKE_READELF "${TALOS_LLVM_READELF}" CACHE FILEPATH "" FORCE)
set(CMAKE_LINKER "${TALOS_LD_LLD}" CACHE FILEPATH "" FORCE)

# ------------------------------------------------------------------------------
# Target GCC runtime DATA inside sysroot
#
# This is not a host GNU toolchain. We only select target files such as:
#   crtbegin*.o, crtend*.o, libgcc.a, libgcc_s.so
#
# No gcc/g++/ld executable in the sysroot is invoked.
# ------------------------------------------------------------------------------

# If an old cache supplied a path for the wrong triple, discard it.
if(TALOS_TARGET_GCC_INSTALL_DIR
   AND NOT TALOS_TARGET_GCC_INSTALL_DIR MATCHES
       "/gcc/${TALOS_GNU_TRIPLE}/[^/]+/?$")
    set(TALOS_TARGET_GCC_INSTALL_DIR "" CACHE PATH
        "GCC installation DATA directory inside target sysroot" FORCE)
endif()

if(NOT TALOS_TARGET_GCC_INSTALL_DIR)
    file(GLOB _talos_gcc_candidates
        LIST_DIRECTORIES TRUE
        "${CMAKE_SYSROOT}/usr/lib/gcc/${TALOS_GNU_TRIPLE}/*"
        "${CMAKE_SYSROOT}/lib/gcc/${TALOS_GNU_TRIPLE}/*")

    set(_talos_gcc_dirs "")

    foreach(_candidate IN LISTS _talos_gcc_candidates)
        if(IS_DIRECTORY "${_candidate}")
            list(APPEND _talos_gcc_dirs "${_candidate}")
        endif()
    endforeach()

    if(_talos_gcc_dirs)
        list(SORT _talos_gcc_dirs COMPARE NATURAL ORDER DESCENDING)
        list(GET _talos_gcc_dirs 0 _talos_selected_gcc_dir)

        set(TALOS_TARGET_GCC_INSTALL_DIR
            "${_talos_selected_gcc_dir}"
            CACHE PATH
            "GCC installation DATA directory inside target sysroot"
            FORCE)
    endif()
endif()

set(_talos_target_driver_flags "")

if(TALOS_TARGET_GCC_INSTALL_DIR)
    message(STATUS
        "Using target GCC runtime data: ${TALOS_TARGET_GCC_INSTALL_DIR}")

    # --gcc-install-dir selects GCC installation data.
    # It does not select/replace ld; ld.lld remains the host executable below.
    string(APPEND _talos_target_driver_flags
        " --gcc-install-dir=${TALOS_TARGET_GCC_INSTALL_DIR}"
        " --gcc-triple=${TALOS_GNU_TRIPLE}"
        " -rtlib=libgcc")
else()
    message(STATUS
        "No target GCC development installation at "
        "${CMAKE_SYSROOT}/usr/lib/gcc/${TALOS_GNU_TRIPLE}; "
        "continuing without --gcc-install-dir")
endif()

set(CMAKE_C_FLAGS_INIT "${_talos_target_driver_flags}")
set(CMAKE_CXX_FLAGS_INIT
    "${_talos_target_driver_flags} -stdlib=libstdc++")

# Select HOST Homebrew LLD without canonicalizing ld.lld to the generic
# `lld` driver.
#
# -B adds the host LLD bin directory to Clang's executable search prefixes.
# -fuse-ld=lld makes the Linux-target Clang driver look for `ld.lld`.
#
# This preserves the argv[0]/program name that selects LLD's ELF driver.
set(_talos_ld_driver_flags
    "-B${TALOS_LLD_ROOT}/bin -fuse-ld=lld")

set(CMAKE_EXE_LINKER_FLAGS_INIT "${_talos_ld_driver_flags}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${_talos_ld_driver_flags}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${_talos_ld_driver_flags}")

# ------------------------------------------------------------------------------
# Search policy
#
# Executable programs -> host
# Target libraries/includes/packages -> sysroot
# ------------------------------------------------------------------------------

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

set(CMAKE_FIND_FRAMEWORK NEVER)
set(CMAKE_FIND_APPBUNDLE NEVER)

# Optional target-side non-standard prefix.
# Keep it in TARGET coordinates; CMAKE_SYSROOT performs re-rooting.
if(IS_DIRECTORY "${CMAKE_SYSROOT}/soc")
    list(APPEND CMAKE_PREFIX_PATH "/soc")
endif()

# ------------------------------------------------------------------------------
# pkg-config
#
# Host pkg-config executable; target .pc data.
# ------------------------------------------------------------------------------

set(ENV{PKG_CONFIG_SYSROOT_DIR} "${CMAKE_SYSROOT}")

set(_talos_pkgconfig_dirs
    "${CMAKE_SYSROOT}/usr/lib/${TALOS_GNU_TRIPLE}/pkgconfig"
    "${CMAKE_SYSROOT}/usr/lib/pkgconfig"
    "${CMAKE_SYSROOT}/usr/share/pkgconfig"
    "${CMAKE_SYSROOT}/lib/${TALOS_GNU_TRIPLE}/pkgconfig"
    "${CMAKE_SYSROOT}/lib/pkgconfig")

if(IS_DIRECTORY "${CMAKE_SYSROOT}/soc/lib/pkgconfig")
    list(APPEND _talos_pkgconfig_dirs
        "${CMAKE_SYSROOT}/soc/lib/pkgconfig")
endif()

list(JOIN _talos_pkgconfig_dirs ":" _talos_pkgconfig_libdir)

set(ENV{PKG_CONFIG_LIBDIR} "${_talos_pkgconfig_libdir}")
unset(ENV{PKG_CONFIG_PATH})

# ------------------------------------------------------------------------------
# Diagnostics
# ------------------------------------------------------------------------------

message(STATUS "Talos aarch64 Linux cross toolchain")
message(STATUS "  clang target        : ${TALOS_TARGET_TRIPLE}")
message(STATUS "  GNU multiarch tuple : ${TALOS_GNU_TRIPLE}")
message(STATUS "  target sysroot      : ${CMAKE_SYSROOT}")
message(STATUS "  host clang          : ${TALOS_CLANG}")
message(STATUS "  host clang++        : ${TALOS_CLANGXX}")
message(STATUS "  host ld.lld         : ${TALOS_LD_LLD}")
message(STATUS "  linker driver flags : ${_talos_ld_driver_flags}")
message(STATUS "  CMAKE_AR            : ${CMAKE_AR}")
message(STATUS "  CMAKE_RANLIB        : ${CMAKE_RANLIB}")
message(STATUS "  target GCC data     : ${TALOS_TARGET_GCC_INSTALL_DIR}")
message(STATUS "  pkg-config libdir   : ${_talos_pkgconfig_libdir}")
