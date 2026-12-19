cmake_minimum_required(VERSION 3.14)
project(WebScrapingSentimentAnalysis LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile_commands.json for IDE / clangd tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CURL REQUIRED)
find_package(LibXml2 REQUIRED)
find_package(Threads REQUIRED)
find_package(SQLite3 REQUIRED)
find_package(ZLIB QUIET)
option(ENABLE_WARNINGS "Enable strict compiler warnings" ON)
option(ENABLE_SANITIZERS "Enable ASan and UBSan (disabled automatically in Release)" OFF)
option(ENABLE_CLANG_TIDY "Enable clang-tidy during build" OFF)
option(CSCRAPE_ENABLE_MLX "Enable Apple Metal GPU acceleration via mlx-c" ON)
set(CSCRAPE_HAS_MLX OFF)

# 1. Strict Compiler Warnings
if(ENABLE_WARNINGS)
    add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()

# 2. Sanitizers (Address + Undefined Behavior)
if(ENABLE_SANITIZERS AND NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

# 3. Static Analysis via clang-tidy
if(ENABLE_CLANG_TIDY)
    find_program(CLANG_TIDY_EXE NAMES clang-tidy)
    if(CLANG_TIDY_EXE)
        set(CMAKE_CXX_CLANG_TIDY "${CLANG_TIDY_EXE}")
    else()
        message(WARNING "clang-tidy requested but not found")
    endif()
endif()

if(APPLE AND CSCRAPE_ENABLE_MLX)
    find_path(MLX_INCLUDE_DIR mlx/mlx.h
        PATHS
            /opt/homebrew/opt/mlx/include
            /usr/local/opt/mlx/include
            /opt/homebrew/include
            /usr/local/include
    )
    find_library(MLX_LIBRARY mlx
        PATHS
            /opt/homebrew/opt/mlx/lib
            /usr/local/opt/mlx/lib
            /opt/homebrew/lib
            /usr/local/lib
    )
    if(MLX_INCLUDE_DIR AND MLX_LIBRARY)
        if(NOT TARGET mlx_cpp)
            add_library(mlx_cpp SHARED IMPORTED)
            set_target_properties(mlx_cpp PROPERTIES
                IMPORTED_LOCATION "${MLX_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${MLX_INCLUDE_DIR}"
            )
        endif()
        set(CSCRAPE_HAS_MLX ON)
        message(STATUS "Apple Metal MLX enabled: ${MLX_LIBRARY}")
    endif()
endif()

add_library(cscrape_warnings INTERFACE)
if(MSVC)
    target_compile_options(cscrape_warnings INTERFACE /W4)
else()
    target_compile_options(cscrape_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

add_library(cscrape_sqlite INTERFACE)
target_link_libraries(cscrape_sqlite INTERFACE ${SQLite3_LIBRARIES})
if(NOT APPLE AND SQLite3_INCLUDE_DIRS AND NOT SQLite3_INCLUDE_DIRS STREQUAL "/usr/include")
    target_include_directories(cscrape_sqlite INTERFACE ${SQLite3_INCLUDE_DIRS})
endif()

add_subdirectory(src/html_parsing)
add_subdirectory(src/web_scraping)
add_subdirectory(src/sentiment_analysis)
add_subdirectory(src/metal_ml)
add_subdirectory(src/pattern_analysis)
add_subdirectory(src/llm_backend)
add_subdirectory(src/intel)
add_subdirectory(src/prefilter)
add_subdirectory(src/chain)
add_subdirectory(src/impact)
add_subdirectory(src/provenance)
add_subdirectory(src/metal_batch)
add_subdirectory(src/batch)
add_subdirectory(src/app)

add_executable(cscrape src/app/main.cpp)
target_include_directories(cscrape PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(cscrape PRIVATE
    app_cli
    batch_runner
    Threads::Threads
    cscrape_warnings
)

install(TARGETS cscrape RUNTIME DESTINATION bin)

enable_testing()
add_subdirectory(tests)

find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Generating Doxygen HTML API documentation into docs/api/"
        VERBATIM
    )
endif()
