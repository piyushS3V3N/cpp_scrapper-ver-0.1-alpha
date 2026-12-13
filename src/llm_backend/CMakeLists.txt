add_library(llm_backend llm_backend.cpp)
target_include_directories(llm_backend
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(llm_backend
    PUBLIC pattern_analysis web_scraping
    PRIVATE cscrape_warnings
)
