cmake_minimum_required(VERSION 3.16)
project(JamSolver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(OpenMP)

set(JAMSOLVER_DATA_DIR "${CMAKE_SOURCE_DIR}/data")
set(JAMSOLVER_DOCS_DIR "${CMAKE_SOURCE_DIR}/docs")

add_executable(equity_engine equity-engine/main.cpp)
target_include_directories(equity_engine PRIVATE equity-engine)
target_compile_options(equity_engine PRIVATE -O3 -Wall -Wextra)
target_compile_definitions(equity_engine PRIVATE
    JAMSOLVER_DATA_DIR="${JAMSOLVER_DATA_DIR}"
)
target_link_libraries(equity_engine PRIVATE Threads::Threads)

add_executable(solver solver/main.cpp)
target_include_directories(solver PRIVATE solver equity-engine)
target_compile_options(solver PRIVATE -O3 -Wall -Wextra)
target_compile_definitions(solver PRIVATE
    JAMSOLVER_DATA_DIR="${JAMSOLVER_DATA_DIR}"
    JAMSOLVER_DOCS_DIR="${JAMSOLVER_DOCS_DIR}"
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(solver PRIVATE OpenMP::OpenMP_CXX)
else()
    message(STATUS "OpenMP not found — building solver without OpenMP parallelisation")
endif()

enable_testing()

add_executable(test_evaluator tests/test_evaluator.cpp)
target_include_directories(test_evaluator PRIVATE equity-engine)
target_compile_options(test_evaluator PRIVATE -O3 -Wall -Wextra)
add_test(NAME test_evaluator COMMAND test_evaluator)

add_executable(bench_evaluator benchmarks/bench_evaluator.cpp)
target_include_directories(bench_evaluator PRIVATE equity-engine)
target_compile_options(bench_evaluator PRIVATE -O3 -Wall -Wextra)

add_executable(bench_scheduling benchmarks/bench_scheduling.cpp)
target_include_directories(bench_scheduling PRIVATE equity-engine)
target_compile_options(bench_scheduling PRIVATE -O3 -Wall -Wextra)
target_link_libraries(bench_scheduling PRIVATE Threads::Threads)

add_executable(analyze_solver tools/analyze_solver.cpp)
target_include_directories(analyze_solver PRIVATE solver equity-engine)
target_compile_options(analyze_solver PRIVATE -O3 -Wall -Wextra)
target_compile_definitions(analyze_solver PRIVATE
    JAMSOLVER_DATA_DIR="${JAMSOLVER_DATA_DIR}"
    JAMSOLVER_DOCS_DIR="${JAMSOLVER_DOCS_DIR}"
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(analyze_solver PRIVATE OpenMP::OpenMP_CXX)
endif()
