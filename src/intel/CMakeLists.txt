add_library(doc_intel
    pdf_parser.cpp
    intel_engine.cpp
    tabular_export.cpp
)
target_include_directories(doc_intel
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(doc_intel
    PUBLIC html_parsing pattern_analysis llm_backend
    PRIVATE cscrape_warnings
)

if(ZLIB_FOUND)
    target_link_libraries(doc_intel PRIVATE ZLIB::ZLIB)
    target_compile_definitions(doc_intel PUBLIC CSCRAPE_HAS_ZLIB=1)
else()
    target_compile_definitions(doc_intel PUBLIC CSCRAPE_HAS_ZLIB=0)
endif()
