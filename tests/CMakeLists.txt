add_executable(cscrape_tests test_main.cpp)
target_include_directories(cscrape_tests PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(cscrape_tests PRIVATE
    sentiment_analysis
    metal_ml
    llm_backend
    cscrape_warnings
)

add_test(NAME cscrape_unit_tests COMMAND cscrape_tests)
