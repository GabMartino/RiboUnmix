# Source from a mapped UNIVIE wrapper after setting an absolute PROJECT_DIR.
# Runtime order: optional module, venv activation, then Python verification.
univie_campaign_load_module() {
    if [[ "${LOAD_PYTHON_MODULE:-0}" == 1 ]]; then
        module load "${PYTHON_MODULE:?Set PYTHON_MODULE to a verified UNIVIE module}"
    fi
}

univie_campaign_activate_venv() {
    local candidate="$1"
    if [[ ! -d "$candidate" ]]; then
        echo "Venv directory does not exist or is inaccessible: $candidate" >&2
        return 2
    fi
    if [[ ! -f "$candidate/bin/activate" ]]; then
        echo "Venv activation file is missing: $candidate/bin/activate" >&2
        return 2
    fi
    # Activation can supply PATH and runtime-library settings. Do not execute
    # Python until these have been applied in the shell that will launch it.
    source "$candidate/bin/activate" || return "$?"
    if [[ -L "$candidate/bin/python" && ! -e "$candidate/bin/python" ]]; then
        echo "Broken Python symlink: $candidate/bin/python -> $(readlink "$candidate/bin/python")" >&2
        # python commonly links to python3, which links to the real module binary.
        if [[ -L "$candidate/bin/python3" ]]; then
            echo "Next link: $candidate/bin/python3 -> $(readlink "$candidate/bin/python3")" >&2
        elif [[ ! -e "$candidate/bin/python3" ]]; then
            echo "No python3 target exists at $candidate/bin/python3" >&2
        fi
        if [[ -f "$candidate/pyvenv.cfg" ]]; then
            echo 'Recorded base interpreter in pyvenv.cfg:' >&2
            sed -n '/^home = /p; /^executable = /p; /^version = /p' "$candidate/pyvenv.cfg" >&2
        fi
        echo "Venv activation has completed, but the interpreter target is unavailable on $(hostname)." >&2
        echo 'Try the CPU batch entrypoint submit_reproducibility_reference_campaign_from_compute_univie.slurm.' >&2
        return 2
    fi
    if [[ ! -x "$candidate/bin/python" ]]; then
        echo "Python executable is missing or not executable: $candidate/bin/python" >&2
        return 2
    fi
    if ! "$candidate/bin/python" --version; then
        echo "Python exists but cannot run in this shell: $candidate/bin/python" >&2
        return 2
    fi
}

univie_campaign_select_venv() {
    local candidate
    local -a usable=() candidates=(
        "${HOME}/venvs/queueing_riboai_venv"
        "${HOME}/venvs/queuing_ribo_venv"
        "${PROJECT_DIR}/.venv"
    )
    if [[ -n "${UNIVIE_VENV_PATH:-}" ]]; then
        candidate="$UNIVIE_VENV_PATH"
    elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
        candidate="$VIRTUAL_ENV"
    else
        for candidate in "${candidates[@]}"; do
            # Probe in a subshell so candidates do not alter each other's
            # environment; activate the selected one in the caller below.
            if (univie_campaign_activate_venv "$candidate") >/dev/null 2>&1; then
                usable+=("$candidate")
            fi
        done
        if [[ "${#usable[@]}" == 1 ]]; then
            candidate="${usable[0]}"
        elif [[ "${#usable[@]}" == 0 ]]; then
            echo "No runnable campaign venv found. Checked:" >&2
            for candidate in "${candidates[@]}"; do (univie_campaign_activate_venv "$candidate") >&2 || true; done
            echo "Set UNIVIE_VENV_PATH to the existing environment used to prepare this campaign." >&2
            return 2
        else
            echo "Multiple runnable environments found; set UNIVIE_VENV_PATH to the campaign's environment:" >&2
            printf '  %s\n' "${usable[@]}" >&2
            return 2
        fi
    fi
    univie_campaign_activate_venv "$candidate" >&2 || return 2
    UNIVIE_VENV_PATH="$(cd "$candidate" && pwd)"
    echo "Campaign Python: $UNIVIE_VENV_PATH/bin/python" >&2
}
