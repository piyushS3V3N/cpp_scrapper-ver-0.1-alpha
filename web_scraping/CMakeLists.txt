add_library(web_scraping web_scraping.cpp)
target_include_directories(web_scraping PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(web_scraping
    PUBLIC html_parsing
    PRIVATE CURL::libcurl Threads::Threads cscrape_warnings
)
