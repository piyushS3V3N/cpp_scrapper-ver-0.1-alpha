add_library(impact_engine impact_engine.cpp)
target_include_directories(impact_engine
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(impact_engine
    PUBLIC doc_intel metal_ml
    PRIVATE cscrape_sqlite cscrape_warnings
)
