LLAMA_DIR := llama/llama.cpp
LLAMA_DIR = llama/llama.cpp
BUILD_DIR = $(LLAMA_DIR)/build

.PHONY: all llama go test clean

all: llama go

# Build llama.cpp static library
llama:
	@echo "==> Building llama.cpp static library"
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && cmake .. -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
	cd $(BUILD_DIR) && cmake --build . --config Release

# Build Go package
go:
	@echo "==> Building Go package"
	go build -x ./...

build: go llama

# Run tests
test:
	@echo "==> Running tests"
	go test ./...

# Clean everything
clean:
	@echo "==> Cleaning build artifacts"
	rm -rf $(BUILD_DIR)
	go clean -cache -testcache -modcache