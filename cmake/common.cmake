include("ggml/cmake/common.cmake")

function(llama_add_compile_flags)
    if (LLAMA_FATAL_WARNINGS)
        if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
            list(APPEND C_FLAGS   -Werror)
            list(APPEND CXX_FLAGS -Werror)
        elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            add_compile_options(/WX)
        endif()
    endif()

    if (LLAMA_ALL_WARNINGS)
        if (NOT MSVC)
            list(APPEND C_FLAGS -Wshadow -Wstrict-prototypes -Wpointer-arith -Wmissing-prototypes
                                -Werror=implicit-int -Werror=implicit-function-declaration)

            list(APPEND CXX_FLAGS -Wmissing-declarations -Wmissing-noreturn)

            list(APPEND WARNING_FLAGS -Wall -Wextra -Wpedantic -Wcast-qual -Wno-unused-function)

            list(APPEND C_FLAGS   ${WARNING_FLAGS})
            list(APPEND CXX_FLAGS ${WARNING_FLAGS})

            ggml_get_flags(${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})

            add_compile_options("$<$<COMPILE_LANGUAGE:C>:${C_FLAGS};${GF_C_FLAGS}>"
                                "$<$<COMPILE_LANGUAGE:CXX>:${CXX_FLAGS};${GF_CXX_FLAGS}>")
        else()
            # todo : msvc
            set(C_FLAGS   "" PARENT_SCOPE)
            set(CXX_FLAGS "" PARENT_SCOPE)
        endif()
    endif()

    if (NOT MSVC)
        if (LLAMA_SANITIZE_THREAD)
            message(STATUS "Using -fsanitize=thread")

            add_compile_options(-fsanitize=thread)
            link_libraries     (-fsanitize=thread)
        endif()

        if (LLAMA_SANITIZE_ADDRESS)
            message(STATUS "Using -fsanitize=address")

            add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
            link_libraries     (-fsanitize=address)
        endif()

        if (LLAMA_SANITIZE_UNDEFINED)
            message(STATUS "Using -fsanitize=undefined")

            add_compile_options(-fsanitize=undefined)
            link_libraries     (-fsanitize=undefined)
        endif()
    endif()
endfunction()

# Exhaustive switch, fallthrough, nodiscard, and Clang -Wthread-safety checks for pure-CPU FSM targets.
function(llama_add_fsm_compile_flags target)
    if (NOT LLAMA_FSM_STRICT_GUARDS)
        return()
    endif()

    if (CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang|IntelLLVM)$")
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Werror=switch;-Werror=switch-enum;-Werror=implicit-fallthrough;-Werror=unused-result>")
    elseif (MSVC)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/we4061;/we4062>")
    endif()

    if (CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Wthread-safety;-Werror=thread-safety>")
    endif()
endfunction()

# Enforce the pure-CPU include firewall via wait_audit.py as a mandatory build prerequisite of target.
function(llama_add_fsm_include_firewall target)
    if (NOT LLAMA_FSM_STRICT_GUARDS)
        return()
    endif()

    set(options STRICT_HEADERS)
    set(oneValueArgs)
    set(multiValueArgs SOURCES)
    cmake_parse_arguments(FSM_FW "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT FSM_FW_SOURCES)
        return()
    endif()

    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(audit_script "${CMAKE_SOURCE_DIR}/scripts/inkling2/wait_audit.py")
    set(stamp_file   "${CMAKE_CURRENT_BINARY_DIR}/${target}-fsm-includes.ok")

    set(strict_flag "")
    if (FSM_FW_STRICT_HEADERS)
        set(strict_flag "--fsm-strict-headers")
    endif()

    add_custom_command(
        OUTPUT  "${stamp_file}"
        COMMAND "${Python3_EXECUTABLE}" -B "${audit_script}"
                --fsm-includes ${strict_flag}
                --root "${CMAKE_SOURCE_DIR}"
                --fsm-files ${FSM_FW_SOURCES}
        COMMAND "${CMAKE_COMMAND}" -E touch "${stamp_file}"
        DEPENDS "${audit_script}" ${FSM_FW_SOURCES}
        COMMENT "Verifying FSM include firewall for ${target}"
        VERBATIM
    )
    add_custom_target("${target}-fsm-includes" DEPENDS "${stamp_file}")
    add_dependencies(${target} "${target}-fsm-includes")
endfunction()
