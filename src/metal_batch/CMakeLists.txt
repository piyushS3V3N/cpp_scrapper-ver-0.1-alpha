add_library(metal_batch metal_batch.cpp)
target_include_directories(metal_batch
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(metal_batch
    PUBLIC llm_backend metal_ml
    PRIVATE CURL::libcurl $<$<BOOL:${CSCRAPE_HAS_MLX}>:mlx_cpp> cscrape_warnings
)
if(APPLE AND CSCRAPE_HAS_MLX)
    target_compile_definitions(metal_batch PUBLIC CSCRAPE_HAS_MLX=1)
else()
    target_compile_definitions(metal_batch PUBLIC CSCRAPE_HAS_MLX=0)
endif()
