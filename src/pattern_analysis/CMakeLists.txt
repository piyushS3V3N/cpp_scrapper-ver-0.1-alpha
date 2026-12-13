add_library(pattern_analysis pattern_analysis.cpp)
target_include_directories(pattern_analysis
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(pattern_analysis
    PUBLIC html_parsing
    PRIVATE cscrape_warnings
)
