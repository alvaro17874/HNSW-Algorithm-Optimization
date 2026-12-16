# HNSW Performance Analysis and Optimization

## Overview

This repository contains the source code and experimental work developed as part of a Bachelor's Thesis in Telecommunications Engineering at the Universitat Politècnica de València (UPV).

The project focuses on the analysis and optimization of the Hierarchical Navigable Small World (HNSW) algorithm for Approximate Nearest Neighbor (ANN) search.

## Objectives

- Study nearest neighbor search algorithms.
- Analyze the impact of HNSW parameters (`M`, `ef` and `efConstruction`).
- Evaluate algorithm performance and scalability.
- Identify computational bottlenecks through C++ profiling.
- Develop and evaluate an adaptive `efConstruction` strategy.

## Repository Structure

| Directory | Description |
|---|---|
| `benchmarks/` | Performance evaluation and benchmark experiments. |
| `experiments/HNSW_Parameter_Analysis/` | HNSW parameter sensitivity and scalability analysis. |
| `experiments/NNS_Nearest_Neighbor_Search/` | Initial nearest neighbor search experiments. |
| `src/profiled/` | Modified HNSW implementation with execution time profiling. |
| `src/adaptive/` | Modified HNSW implementation with adaptive index construction. |

## Main Contributions

The original HNSWLib implementation was instrumented using C++ and `std::chrono` to identify computational bottlenecks during index construction.

Based on this analysis, an adaptive `efConstruction` strategy was implemented and experimentally evaluated to investigate the trade-off between construction time and search performance.

## Technologies

- C++
- Python
- HNSWLib
- ANN-Benchmarks

## Thesis

The complete theoretical background, methodology, experimental results and conclusions are available in the [Bachelor's Thesis](Thesis.pdf).

## References

- [HNSWLib – Original implementation](https://github.com/nmslib/hnswlib)
- [HNSW – Original research paper](https://arxiv.org/abs/1603.09320)
- [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks)

## License

See the [LICENSE](LICENSE) file for details.
