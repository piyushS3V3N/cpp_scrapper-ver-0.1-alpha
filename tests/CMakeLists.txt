find_package(GTest QUIET)
if(NOT GTest_FOUND)
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    foreach(_gtest_target gtest gtest_main)
        if(TARGET ${_gtest_target})
            target_compile_options(${_gtest_target} PRIVATE -w)
        endif()
    endforeach()
endif()

add_executable(cscrape_tests test_main.cpp)
target_include_directories(cscrape_tests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(cscrape_tests PRIVATE
    sentiment_analysis
    metal_ml
    doc_intel
    cscrape_warnings
    GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(cscrape_tests)
