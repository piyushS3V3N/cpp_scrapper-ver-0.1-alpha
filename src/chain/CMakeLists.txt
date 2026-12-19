add_library(chain_tracker chain_tracker.cpp)
target_include_directories(chain_tracker
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(chain_tracker
    PUBLIC section_prefilter doc_intel
    PRIVATE cscrape_sqlite cscrape_warnings
)
