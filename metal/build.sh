#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p .build
swiftc -O -module-cache-path .build/swift-cache -emit-library -module-name VRAM16 \
  VRAM16/Sources/VRAM16/*.swift -o .build/libVRAM16.dylib \
  -Xlinker -install_name -Xlinker @rpath/libVRAM16.dylib
CLANG_MODULE_CACHE_PATH="$PWD/.build/clang-cache" clang++ -std=c++17 -fobjc-arc -O2 \
  -IVRAM16/include project.mm -L.build -lVRAM16 -Wl,-rpath,@loader_path/.build \
  -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -dynamiclib -o project.dylib
