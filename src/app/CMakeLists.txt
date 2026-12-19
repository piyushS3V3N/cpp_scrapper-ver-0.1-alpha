add_library(app_cli cli_helpers.cpp)
target_include_directories(app_cli
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(app_cli
    PUBLIC sentiment_analysis metal_ml doc_intel batch_runner
    PRIVATE cscrape_warnings
)
