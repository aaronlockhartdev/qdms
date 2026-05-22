#!/bin/sh

# Check if we are at the Git project root
if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
    # Case 1: Not in any Git repository at all
    echo "Warning: Not inside any Git repository" >&2
    printf "Do you want to continue anyway? (y/n) "
    read -r answer
    case "$answer" in
        [yY]*) echo "Continuing..." ;;
        *) echo "Aborted." >&2; exit 1 ;;
    esac
else
    # We are inside a Git repository – check if at top level
    top_level=$(git rev-parse --show-toplevel)
    if [ "$(pwd)" != "$top_level" ]; then
        # Case 2: Inside a Git repo but not the root
        echo "Warning: Inside Git repository but not at project root" >&2
        echo "  Current directory: $(pwd)" >&2
        echo "  Project root: $top_level" >&2
        printf "Do you want to continue anyway? (y/n) "
        read -r answer
        case "$answer" in
            [yY]*) echo "Continuing..." ;;
            *) echo "Aborted." >&2; exit 1 ;;
        esac
    fi
    # If we reach here, we are at the project root → no warning
fi

sync_repo() {
    dir="$1"
    url="$2"

    if [ -d "$dir" ]; then
        # Directory exists → navigate into it and run git pull.
        # The subshell prevents changing the caller’s current directory.
        (cd "$dir" && git pull)
    else
        # Directory does not exist → clone the repository.
        git clone "$url" "$dir"
    fi
}

mkdir -p ./reference
sync_repo "./reference/Model-Optimizer" "https://github.com/NVIDIA/Model-Optimizer.git"
sync_repo "./reference/nano-vllm" "https://github.com/GeeeekExplorer/nano-vllm.git"
sync_repo "./reference/peft" "https://github.com/huggingface/peft.git"
curl --skip-existing -o "./reference/Inference-Time Hyper-Scaling with KV Cache Compression.md" "https://arxiv2md.org/api/markdown?url=https://arxiv.org/abs/2506.05345"
