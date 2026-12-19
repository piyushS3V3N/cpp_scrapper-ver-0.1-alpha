add_library(section_prefilter section_prefilter.cpp)
target_include_directories(section_prefilter
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(section_prefilter
    PUBLIC doc_intel
    PRIVATE cscrape_sqlite cscrape_warnings
)
