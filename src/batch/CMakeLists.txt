add_library(batch_runner batch_runner.cpp)
target_include_directories(batch_runner
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(batch_runner
    PUBLIC
        section_prefilter
        chain_tracker
        impact_engine
        provenance
        metal_batch
    PRIVATE Threads::Threads cscrape_warnings
)
