cmake_minimum_required(VERSION 3.26)
project(macseek LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(MACSEEK_BUILD_METAL "Build macOS Metal kernels, engine, and GPU tests" ${APPLE})
option(MACSEEK_REQUIRE_NODE_TESTS "Fail configure if node is unavailable for web UI tests" OFF)
option(MACSEEK_REQUIRE_PLAYWRIGHT_TESTS "Fail configure if Python playwright is unavailable for responsive web UI tests" OFF)

find_program(CCACHE ccache)
if(CCACHE)
  set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE})
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(APPLE)
  set(MACSEEK_APPLE_MCPU "native" CACHE STRING "Apple Silicon -mcpu target (e.g. native or apple-m1 for portable releases)")
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=${MACSEEK_APPLE_MCPU} -DNDEBUG")
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()

find_package(Threads REQUIRED)

if(MACSEEK_BUILD_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR "MACSEEK_BUILD_METAL=ON requires macOS / Apple Silicon")
  endif()
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  if(CCACHE)
    set(CMAKE_OBJCXX_COMPILER_LAUNCHER ${CCACHE})
  endif()
  set(CMAKE_OBJCXX_FLAGS_RELEASE "-O3 -mcpu=${MACSEEK_APPLE_MCPU} -DNDEBUG")
  set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -fobjc-arc")

  # ---- Metal kernels: bundle src/kernels/*.metal into build/macseek.metal, compile-check with `metalc`
  # (newLibraryWithSource, Metal 4), and precompile build/macseek.metallib when `xcrun metal` + `xcrun metallib`
  # are available (falling back cleanly to build/macseek.metal when offline Metal CLI tools are absent). ----
  add_executable(metalc ${CMAKE_SOURCE_DIR}/tools/metalc/metalc.mm)
  target_compile_options(metalc PRIVATE -fobjc-arc)
  target_link_libraries(metalc PRIVATE "-framework Metal" "-framework Foundation")
  file(GLOB METAL_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/*.metal)
  file(GLOB METAL_HDRS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/*.h)
  set(METALLIB_SRC ${CMAKE_BINARY_DIR}/macseek.metal)
  set(METALLIB_BIN ${CMAKE_BINARY_DIR}/macseek.metallib)
  find_program(XCRUN_EXECUTABLE xcrun)
  set(HAVE_OFFLINE_METAL FALSE)
  if(XCRUN_EXECUTABLE)
    execute_process(COMMAND ${XCRUN_EXECUTABLE} -sdk macosx -f metal
                    RESULT_VARIABLE _metal_rc OUTPUT_QUIET ERROR_QUIET)
    execute_process(COMMAND ${XCRUN_EXECUTABLE} -sdk macosx -f metallib
                    RESULT_VARIABLE _metallib_rc OUTPUT_QUIET ERROR_QUIET)
    if(_metal_rc EQUAL 0 AND _metallib_rc EQUAL 0)
      set(HAVE_OFFLINE_METAL TRUE)
    endif()
  endif()
  if(HAVE_OFFLINE_METAL)
    message(STATUS "MacSeek: offline Metal CLI found; precompiling ${METALLIB_BIN} (fallback: ${METALLIB_SRC})")
    set(METALLIB ${METALLIB_BIN})
    add_custom_command(OUTPUT ${METALLIB_SRC} ${METALLIB_BIN}
      COMMAND metalc --metallib ${METALLIB_BIN} ${METALLIB_SRC} ${METAL_SRCS}
      DEPENDS metalc ${METAL_SRCS} ${METAL_HDRS} VERBATIM)
    add_custom_target(metallib ALL DEPENDS ${METALLIB_SRC} ${METALLIB_BIN})
  else()
    message(STATUS "MacSeek: offline Metal CLI unavailable; using bundled source ${METALLIB_SRC}")
    set(METALLIB ${METALLIB_SRC})
    add_custom_command(OUTPUT ${METALLIB_SRC}
      COMMAND metalc ${METALLIB_SRC} ${METAL_SRCS}
      DEPENDS metalc ${METAL_SRCS} ${METAL_HDRS} VERBATIM)
    add_custom_target(metallib ALL DEPENDS ${METALLIB_SRC})
  endif()
else()
  message(STATUS "MACSEEK_BUILD_METAL=OFF: building portable CPU macseek_core and cpu-labeled tests only; Metal GPU tests and Apple Silicon benchmarks are untested on non-Apple hosts until local Apple Silicon verification.")
endif()

# ---- portable CPU core library (no Metal / Objective-C++ dependencies) ----
file(GLOB_RECURSE CORE_SRCS CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/src/core/*.cpp
  ${CMAKE_SOURCE_DIR}/src/gguf/*.cpp
  ${CMAKE_SOURCE_DIR}/src/kernels/*.cpp
  ${CMAKE_SOURCE_DIR}/src/model/*.cpp
  ${CMAKE_SOURCE_DIR}/src/sample/*.cpp
  ${CMAKE_SOURCE_DIR}/src/tok/*.cpp
  ${CMAKE_SOURCE_DIR}/src/server/*.cpp)
list(APPEND CORE_SRCS
  ${CMAKE_SOURCE_DIR}/src/store/engram.cpp
  ${CMAKE_SOURCE_DIR}/src/store/io_pool.cpp
  ${CMAKE_SOURCE_DIR}/src/store/memguard.cpp
  ${CMAKE_SOURCE_DIR}/src/store/policy.cpp)
add_library(macseek_core STATIC ${CORE_SRCS})
target_include_directories(macseek_core PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(macseek_core PUBLIC Threads::Threads)

if(MACSEEK_BUILD_METAL)
  # ---- macOS Metal engine library (links portable macseek_core) ----
  file(GLOB_RECURSE METAL_LIB_SRCS CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/src/core/*.mm
    ${CMAKE_SOURCE_DIR}/src/store/*.mm
    ${CMAKE_SOURCE_DIR}/src/kernels/*.mm
    ${CMAKE_SOURCE_DIR}/src/model/*.mm
    ${CMAKE_SOURCE_DIR}/src/server/*.mm)
  list(APPEND METAL_LIB_SRCS ${CMAKE_SOURCE_DIR}/src/store/weights.cpp)
  add_library(macseek_lib STATIC ${METAL_LIB_SRCS})
  target_include_directories(macseek_lib PUBLIC ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(macseek_lib PUBLIC
    MACSEEK_HAS_METAL=1
    MACSEEK_METALLIB="${METALLIB}"
    MACSEEK_METAL_SOURCE="${METALLIB_SRC}")
  target_link_libraries(macseek_lib PUBLIC macseek_core "-framework Metal" "-framework Foundation" "-framework QuartzCore" "-framework ImageIO" "-framework CoreGraphics")
  add_dependencies(macseek_lib metallib)

  file(GLOB APP_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/app/*.cpp ${CMAKE_SOURCE_DIR}/src/app/*.mm)
  if(APP_SRCS)
    add_executable(macseek ${APP_SRCS})
    target_link_libraries(macseek PRIVATE macseek_lib)
  endif()
endif()

# ---- tests: portable tests/test_*.cpp link macseek_core (label: cpu); Metal tests link macseek_lib (label: metal_gpu) ----
enable_testing()
file(GLOB REF_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/ref/*.cpp)
if(REF_SRCS)
  add_library(macseek_ref STATIC ${REF_SRCS})
  target_include_directories(macseek_ref PUBLIC ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(macseek_ref PUBLIC macseek_core)
endif()

file(GLOB CPU_TEST_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.cpp)
foreach(t ${CPU_TEST_SRCS})
  get_filename_component(n ${t} NAME_WE)
  add_executable(${n} ${t})
  target_link_libraries(${n} PRIVATE macseek_core)
  if(REF_SRCS)
    target_link_libraries(${n} PRIVATE macseek_ref)
  endif()
  add_test(NAME ${n} COMMAND ${n})
  set_tests_properties(${n} PROPERTIES LABELS "cpu")
endforeach()

find_program(NODE_EXECUTABLE node)
if(NODE_EXECUTABLE)
  add_test(NAME test_web_markdown
           COMMAND ${NODE_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_web_markdown.mjs)
  set_tests_properties(test_web_markdown PROPERTIES LABELS "cpu")
  add_test(NAME test_web_ui
           COMMAND ${NODE_EXECUTABLE} --test ${CMAKE_SOURCE_DIR}/tests/test_web_ui.mjs)
  set_tests_properties(test_web_ui PROPERTIES LABELS "cpu")
  add_test(NAME test_docs_parity
           COMMAND ${NODE_EXECUTABLE} --test ${CMAKE_SOURCE_DIR}/tests/test_docs_parity.mjs)
  set_tests_properties(test_docs_parity PROPERTIES LABELS "cpu")
elseif(MACSEEK_REQUIRE_NODE_TESTS)
  message(FATAL_ERROR "MACSEEK_REQUIRE_NODE_TESTS=ON but `node` was not found in PATH")
else()
  message(STATUS "MacSeek: `node` not found; skipping test_web_markdown, test_web_ui, and test_docs_parity")
endif()

if(NOT DEFINED Python3_FIND_STRATEGY)
  set(Python3_FIND_STRATEGY LOCATION)
endif()
find_package(Python3 COMPONENTS Interpreter QUIET)
set(HAVE_PLAYWRIGHT_PYTHON FALSE)
if(Python3_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import playwright.sync_api"
                  RESULT_VARIABLE _playwright_rc OUTPUT_QUIET ERROR_QUIET)
  if(_playwright_rc EQUAL 0)
    set(HAVE_PLAYWRIGHT_PYTHON TRUE)
  endif()
endif()
if(HAVE_PLAYWRIGHT_PYTHON)
  add_test(NAME test_web_header_responsive
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_web_header_responsive.py)
  set_tests_properties(test_web_header_responsive PROPERTIES LABELS "cpu")
elseif(MACSEEK_REQUIRE_PLAYWRIGHT_TESTS)
  message(FATAL_ERROR "MACSEEK_REQUIRE_PLAYWRIGHT_TESTS=ON but Python 3 with `playwright.sync_api` was not found")
else()
  message(STATUS "MacSeek: Python 3 with `playwright` not found; skipping test_web_header_responsive")
endif()

if(MACSEEK_BUILD_METAL)
  file(GLOB METAL_TEST_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.mm)
  foreach(t ${METAL_TEST_SRCS})
    get_filename_component(n ${t} NAME_WE)
    add_executable(${n} ${t})
    target_link_libraries(${n} PRIVATE macseek_lib)
    if(REF_SRCS)
      target_link_libraries(${n} PRIVATE macseek_ref)
    endif()
    add_test(NAME ${n} COMMAND ${n})
    set_tests_properties(${n} PROPERTIES LABELS "metal_gpu")
  endforeach()

  # ---- microbenchmarks: bench/*.cpp|mm ----
  file(GLOB BENCH_SRCS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/bench/*.cpp ${CMAKE_SOURCE_DIR}/bench/*.mm)
  foreach(b ${BENCH_SRCS})
    get_filename_component(n ${b} NAME_WE)
    add_executable(bench_${n} ${b})
    target_link_libraries(bench_${n} PRIVATE macseek_lib)
  endforeach()
endif()
