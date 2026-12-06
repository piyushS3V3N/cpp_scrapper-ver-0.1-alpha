add_library(sentiment_analysis sentiment_analysis.cpp)
target_include_directories(sentiment_analysis PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(sentiment_analysis
    PUBLIC web_scraping
    PRIVATE cscrape_warnings
)
