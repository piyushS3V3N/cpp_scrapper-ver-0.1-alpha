add_library(provenance provenance.cpp)
target_include_directories(provenance
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(provenance
    PUBLIC section_prefilter doc_intel
    PRIVATE cscrape_warnings
)
