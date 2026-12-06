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

option(CSCRAPE_ENABLE_MLX "Enable Apple Metal GPU acceleration via mlx-c" ON)
set(CSCRAPE_HAS_MLX OFF)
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

add_subdirectory(html_parsing)
add_subdirectory(web_scraping)
add_subdirectory(sentiment_analysis)
add_subdirectory(metal_ml)
add_subdirectory(pattern_analysis)
add_subdirectory(llm_backend)

add_executable(cscrape main.cpp)
target_include_directories(cscrape PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cscrape PRIVATE
    sentiment_analysis
    metal_ml
    llm_backend
    Threads::Threads
    cscrape_warnings
)

enable_testing()
add_subdirectory(tests)
