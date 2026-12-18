# Source this file for Conda CUDA toolkits with split headers and libraries.
_videoturbo_cuda_env() {
    local target lib
    if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null; then
        export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    fi
    if [[ -n "${CUDA_HOME:-}" ]]; then
        export PATH="$CUDA_HOME/bin:$PATH"
        target="$CUDA_HOME/targets/$(uname -m)-linux"
        if [[ -f "$target/include/crt/host_defines.h" ]]; then
            export CPATH="$target/include${CPATH:+:$CPATH}"
        fi
        for lib in "$CUDA_HOME/lib" "$target/lib" "$CUDA_HOME/lib64"; do
            if [[ -f "$lib/libcudart.so" ]]; then
                export LIBRARY_PATH="$lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
            fi
        done
    fi
}
_videoturbo_cuda_env
unset -f _videoturbo_cuda_env
