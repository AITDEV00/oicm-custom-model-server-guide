#!/bin/bash
# =============================================================================
# MLOps Model Server Onboarding Script  (generic — serves every engine subfolder)
# =============================================================================
# This script onboards a single model server to the OICM platform.
#
# Engine configuration lives in a per-engine subfolder containing:
#     .env          credentials + engine settings   (from example.env)
#     config.json   server_arguments / inference_arguments / tasks_base_url
#
# You pick the subfolder with --config, so ONE copy of this script serves any
# number of engines:
#
#   ./onboard.sh --config nim-nemotron-transcribe-1.0.0
#   ./onboard.sh --config vllm-0.20.0 --dry-run
#   cd vllm-0.20.0 && ../onboard.sh --dry-run      # legacy: cwd is the config
#
# Safety: --config REFUSES to fall back to the current directory. Silently
# onboarding the wrong engine is worse than an error.
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# =============================================================================
# Parse Arguments
# =============================================================================
CONFIG_DIR=""
DRY_RUN=false

usage() {
    cat <<EOF
Usage: $0 [--config <engine-dir>] [--dry-run]

  --config, -c <dir>   Engine subfolder holding .env and config.json.
                       Relative paths resolve against $(basename "$SCRIPT_DIR")/.
  --dry-run, -d        Print the payload without sending any request.
  --list, -l           List available engine subfolders and exit.
  --help, -h           This message.

Available engines:
$(list_engines | sed 's/^/  /')
EOF
}

list_engines() {
    local d
    for d in "$SCRIPT_DIR"/*/; do
        [[ -d "$d" ]] || continue
        [[ -f "${d}example.env" || -f "${d}.env" ]] || continue
        basename "$d"
    done
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config|-c)  CONFIG_DIR="${2:-}"; shift 2 ;;
        --dry-run|-d) DRY_RUN=true; shift ;;
        --list|-l)    list_engines; exit 0 ;;
        --help|-h)    usage; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)" >&2; exit 1 ;;
    esac
done

# Resolve the engine folder.
if [[ -n "$CONFIG_DIR" ]]; then
    # Allow either an absolute path or a name relative to this script's folder.
    if [[ "$CONFIG_DIR" != /* ]]; then
        CONFIG_DIR="${SCRIPT_DIR}/${CONFIG_DIR}"
    fi
    if [[ ! -d "$CONFIG_DIR" ]]; then
        echo "Error: engine folder not found: $CONFIG_DIR" >&2
        echo "Available engines:" >&2
        list_engines | sed 's/^/  /' >&2
        exit 1
    fi
else
    # Legacy mode: the script sits INSIDE an engine folder, OR the caller cd'd
    # into one. Prefer the working directory when it looks like an engine
    # folder, otherwise the script directory, and only error if the script
    # directory is actually the shared multi-engine folder.
    if [[ -f "$PWD/.env" || -f "$PWD/example.env" ]]; then
        CONFIG_DIR="$PWD"
    elif compgen -G "$SCRIPT_DIR/*/example.env" >/dev/null || compgen -G "$SCRIPT_DIR/*/.env" >/dev/null; then
        echo "Error: this is the shared onboarding folder; use --config <engine>." >&2
        echo "Available engines:" >&2
        list_engines | sed 's/^/  /' >&2
        exit 1
    else
        CONFIG_DIR="$SCRIPT_DIR"
    fi
fi
CONFIG_DIR="$(cd "$CONFIG_DIR" && pwd)"
echo "Engine config: $CONFIG_DIR"

# Load environment variables from the engine folder's .env
ENV_FILE="${CONFIG_DIR}/.env"
if [[ ! -f "$ENV_FILE" ]]; then
    echo "Error: .env file not found at $ENV_FILE"
    echo "  Copy the template and fill in credentials:"
    echo "    cp \"${CONFIG_DIR}/example.env\" \"${CONFIG_DIR}/.env\""
    exit 1
fi

# Source the .env file
set -a
source "$ENV_FILE"
set +a

# Check for dry-run flag
if [[ "$DRY_RUN" == true ]]; then
    echo "=== DRY RUN MODE - No requests will be sent ==="
fi

# =============================================================================
# Functions
# =============================================================================

# Normalize an image reference to the TENANT-RELATIVE form the platform expects.
#
# OICM prepends its own registry host AND tenant prefix when it pulls, so the
# `devices` value must NOT contain them. Every working catalog entry stores e.g.
#     openinnovationai/platform/mlops/mlops-serving/vllm:0.27.1-cu129
# not
#     registry.adeoaiengine.ecouncil.ae/openinnovationai/platform/...
#
# Supplying the fully-qualified reference produces a doubled path
#     registry...ae/registry...ae/openinnovationai/...
# which the node fails to pull: ErrImagePull -> 401 Unauthorized -> ImagePullBackOff.
#
# This strips a leading registry host (anything containing '.' or ':' before the
# first '/', or a 'localhost' style prefix). A bare first segment with no dot
# (e.g. "openinnovationai") is left alone -- that is already tenant-relative.
normalize_image_ref() {
    local ref="$1"
    local first="${ref%%/*}"
    # strip scheme if someone pasted https://host/...
    ref="${ref#http://}"
    ref="${ref#https://}"
    first="${ref%%/*}"
    case "$first" in
        *.*|*:*|localhost)
            # looks like a registry hostname -> drop it
            if [[ "$ref" == */* ]]; then
                ref="${ref#*/}"
            fi
            ;;
    esac
    echo "$ref"
}

# Parse "device1=image1,device2=image2" into a JSON object.
# Normalizes nvidia variants (nvidia-hopper, nvidia-turing) to "nvidia".
parse_devices_to_json() {
    local devices_str="$1"
    local result="{}"
    local pair key val
    local IFS=","
    for pair in $devices_str; do
        key="${pair%%=*}"
        val="${pair#*=}"
        case "$key" in
            nvidia|nvidia-hopper|nvidia-turing)
                key="nvidia"
                ;;
        esac
        val=$(normalize_image_ref "$val")
        if [[ "$val" == */*.* ]]; then
            : # has a tag; fine
        elif [[ "$val" == */*:* ]]; then
            : # port in remaining path (unlikely) -- leave to platform
        else
            echo "Warning: image reference '${pair#*=}' has no tag; the platform will pull ':latest'." >&2
        fi
        result=$(echo "$result" | jq --arg k "$key" --arg v "$val" '. + {($k): $v}')
    done
    echo "$result"
}

# =============================================================================
# Configuration Resolution
# =============================================================================

if [[ -z "$DEVICES" ]]; then
    echo "Error: DEVICES is not set in .env file."
    exit 1
fi

FINAL_DEVICES_JSON=$(parse_devices_to_json "$DEVICES")
FINAL_DISPLAY_NAME="$MODEL_SERVER_NAME"

print_config() {
    echo ""
    echo "=== Model Server Configuration ==="
    echo "Display Name:    $FINAL_DISPLAY_NAME"
    echo "Tag/Version:     $MODEL_SERVER_TAG"
    echo "Family:          $MODEL_SERVER_FAMILY"
    echo "Task Types:      $TASK_TYPES"
    echo "Health Check:    $HEALTH_CHECK_ENDPOINT"
    echo "Enable Metrics:  $ENABLE_METRICS"
    echo "Multi-node:      $MULTINODE_INFERENCE_SUPPORT"
    echo "OICM Host:       $OICM_HOST"
    echo "Devices:"
    echo "$FINAL_DEVICES_JSON" | jq -r 'to_entries[] | "  \(.key): \(.value)"'
    echo "=================================="
    echo ""
}

authenticate() {
    echo "Authenticating with $AUTH_BASE_URL..."

    local auth_url="${AUTH_BASE_URL}/realms/admin/protocol/openid-connect/token"
    local auth_payload="client_id=admin&username=${APPLICATION_ADMIN_USERNAME}&password=${APPLICATION_ADMIN_PASSWORD}&grant_type=password&scope=openid"

    local response
    response=$(curl -s -k -X POST "$auth_url" \
        -H "Content-Type: application/x-www-form-urlencoded" \
        -d "$auth_payload")

    ACCESS_TOKEN=$(echo "$response" | jq -r '.access_token')

    if [[ "$ACCESS_TOKEN" == "null" ]] || [[ -z "$ACCESS_TOKEN" ]]; then
        echo "Error: Authentication failed"
        echo "Response: $response"
        exit 1
    fi

    echo "Authentication successful."
}

read_json_file() {
    local json_path="$1"

    # If path is empty or not set, return empty JSON
    if [[ -z "$json_path" ]]; then
        echo "{}"
        return
    fi

    # Check if path is relative or absolute
    if [[ "$json_path" != /* ]]; then
        json_path="${CONFIG_DIR}/${json_path}"
    fi

    if [[ ! -f "$json_path" ]]; then
        # Output warning to stderr so it doesn't interfere with JSON output
        echo "Note: JSON file not found at $json_path. Using empty arguments." >&2
        echo "{}"
        return
    fi

    cat "$json_path"
}

build_payload() {
    local json_data
    json_data=$(read_json_file "$MODEL_SERVER_ARGS_JSON")

    # Extract components from JSON file
    local server_arguments
    local inference_arguments
    local tasks_base_url
    local lora_config
    local lora_modules_separator
    local supported_auto_scaling_metrics
    local supported_models_architectures

    server_arguments=$(echo "$json_data" | jq -c '.server_arguments // []')
    inference_arguments=$(echo "$json_data" | jq -c '.inference_arguments // []')
    tasks_base_url=$(echo "$json_data" | jq -c '.tasks_base_url // []')
    lora_config=$(echo "$json_data" | jq -r '.lora_config // empty')
    lora_modules_separator=$(echo "$json_data" | jq -r '.lora_modules_separator // empty')
    supported_auto_scaling_metrics=$(echo "$json_data" | jq -c '.supported_auto_scaling_metrics // []')
    supported_models_architectures=$(echo "$json_data" | jq -c '.supported_models_architectures // []')

    # Convert task types from comma-separated to JSON array
    local task_types_array
    task_types_array=$(echo "$TASK_TYPES" | tr ',' '\n' | jq -R . | jq -s .)

    # Convert LoRA tasks from comma-separated to JSON array
    local lora_tasks_array="[]"
    if [[ -n "$LORA_TASKS" ]]; then
        lora_tasks_array=$(echo "$LORA_TASKS" | tr ',' '\n' | jq -R . | jq -s .)
    fi

    # Convert enable_metrics to boolean
    local enable_metrics_bool="true"
    if [[ "$ENABLE_METRICS" == "false" ]] || [[ "$ENABLE_METRICS" == "0" ]]; then
        enable_metrics_bool="false"
    fi

    # Convert multinode_inference_support to boolean (default false)
    local multinode_inference_support_bool="false"
    if [[ "$MULTINODE_INFERENCE_SUPPORT" == "true" ]] || [[ "$MULTINODE_INFERENCE_SUPPORT" == "1" ]]; then
        multinode_inference_support_bool="true"
    fi

    # Generate UUID for the model server
    local generated_id
    generated_id=$(uuidgen | tr '[:upper:]' '[:lower:]')

    # Build the payload
    local payload
    payload=$(jq -n \
        --arg id "$generated_id" \
        --arg name "$FINAL_DISPLAY_NAME" \
        --arg tag "$MODEL_SERVER_TAG" \
        --arg family "$MODEL_SERVER_FAMILY" \
        --argjson devices "$FINAL_DEVICES_JSON" \
        --argjson task_types "$task_types_array" \
        --arg startup_command "$STARTUP_COMMAND" \
        --argjson server_arguments "$server_arguments" \
        --argjson inference_arguments "$inference_arguments" \
        --argjson tasks_base_url "$tasks_base_url" \
        --arg health_check "$HEALTH_CHECK_ENDPOINT" \
        --argjson enable_metrics "$enable_metrics_bool" \
        --argjson supported_auto_scaling_metrics "$supported_auto_scaling_metrics" \
        --arg lora_config "$lora_config" \
        --arg lora_modules_separator "$lora_modules_separator" \
        --argjson lora_tasks "$lora_tasks_array" \
        --argjson supported_models_architectures "$supported_models_architectures" \
        --argjson multinode_inference_support "$multinode_inference_support_bool" \
        '{
            "_id": $id,
            "id": $id,
            "name": $name,
            "tag": $tag,
            "family": (if $family == "" then null else $family end),
            "devices": $devices,
            "task_types": $task_types,
            "startup_command": (if $startup_command == "" then null else $startup_command end),
            "server_arguments": $server_arguments,
            "inference_arguments": $inference_arguments,
            "tasks_base_url": $tasks_base_url,
            "enabled": true,
            "health_check_endpoint": $health_check,
            "enable_metrics": $enable_metrics,
            "supported_auto_scaling_metrics": $supported_auto_scaling_metrics,
            "lora_config": (if $lora_config == "" then null else $lora_config end),
            "lora_modules_separator": (if $lora_modules_separator == "" then null else $lora_modules_separator end),
            "supported_tasks_with_lora_adapters": $lora_tasks,
            "supported_models_architectures": $supported_models_architectures,
            "multinode_inference_support": $multinode_inference_support
        }')

    echo "$payload"
}

create_model_server() {
    local payload="$1"

    # Look for an existing entry with the same name+tag so a re-run corrects it
    # instead of creating a duplicate. The platform has no unique constraint on
    # name/tag, so a blind POST after a mistake (e.g. a wrong image path) leaves
    # the bad record behind and adds a second one.
    local existing_id
    existing_id=$(find_existing_model_server_id)

    local method="POST"
    local url="${OICM_HOST}/api/v1/model_servers"
    local send_payload="$payload"
    if [[ -n "$existing_id" ]]; then
        method="PATCH"
        url="${OICM_HOST}/api/v1/model_servers/${existing_id}"
        # The PATCH schema is NARROWER than the POST schema: it forbids
        # read-only/computed fields that POST accepts. Sending the create
        # payload verbatim yields 400 with pydantic "extra_forbidden" on
        # _id, id, tasks_base_url, supported_auto_scaling_metrics,
        # lora_modules_separator and multinode_inference_support.
        send_payload=$(strip_create_only_fields "$payload")
        echo "Existing model server found (id=$existing_id); updating it (PATCH)..."
    else
        echo "Creating model server..."
    fi

    local response
    local http_code

    # Make the request and capture both response body and HTTP code
    response=$(curl -s -k -w "\n%{http_code}" -X "$method" "$url" \
        -H "Authorization: Bearer $ACCESS_TOKEN" \
        -H "Content-Type: application/json" \
        -d "$send_payload")

    # Extract HTTP code from response
    http_code=$(echo "$response" | tail -n1)
    response_body=$(echo "$response" | sed '$d')

    if [[ "$http_code" -ge 200 ]] && [[ "$http_code" -lt 300 ]]; then
        echo ""
        echo "=== SUCCESS ==="
        if [[ -n "$existing_id" ]]; then
            echo "Model Server '$FINAL_DISPLAY_NAME' updated successfully!"
            echo "ID: $existing_id"
        else
            echo "Model Server '$FINAL_DISPLAY_NAME' onboarded successfully!"
        fi
        echo "HTTP Status: $http_code"
        echo ""
    else
        echo ""
        echo "=== ERROR ==="
        echo "Failed to $([ -n "$existing_id" ] && echo update || echo create) model server"
        echo "HTTP Status: $http_code"
        echo "Response: $response_body"
        echo ""
        exit 1
    fi
}

# Find the id of an existing model server whose name AND tag match the config.
# Prints the id, or nothing when no match. Requires $ACCESS_TOKEN.
find_existing_model_server_id() {
    local listing
    listing=$(curl -s -k -H "Authorization: Bearer $ACCESS_TOKEN" \
        "${OICM_HOST}/api/v1/model_servers/summary" 2>/dev/null) || return 0
    echo "$listing" | jq -r --arg n "$MODEL_SERVER_NAME" --arg t "$MODEL_SERVER_TAG" '
        (if type == "array" then . else (.data // .items // []) end)
        | map(select(.name == $n and ((.tag // "") == $t)))
        | .[0].id // empty' 2>/dev/null
}

# Remove fields the PATCH schema rejects but POST requires. Discovered by
# probing the live API; the server returns pydantic extra_forbidden for each.
strip_create_only_fields() {
    local payload="$1"
    echo "$payload" | jq 'del(._id, .id, .tasks_base_url,
        .supported_auto_scaling_metrics, .lora_modules_separator,
        .multinode_inference_support)'
}

# =============================================================================
# Main Execution
# =============================================================================

# Check required tools
for cmd in curl jq uuidgen; do
    if ! command -v "$cmd" &> /dev/null; then
        echo "Error: Required command '$cmd' is not installed."
        exit 1
    fi
done

# Validate required environment variables
required_vars=(
    "OICM_HOST"
    "AUTH_BASE_URL"
    "APPLICATION_ADMIN_USERNAME"
    "APPLICATION_ADMIN_PASSWORD"
    "MODEL_SERVER_NAME"
    "MODEL_SERVER_TAG"
    "TASK_TYPES"
    "HEALTH_CHECK_ENDPOINT"
)

for var in "${required_vars[@]}"; do
    if [[ -z "${!var}" ]]; then
        echo "Error: Required environment variable $var is not set in .env file"
        exit 1
    fi
done

# Print configuration
print_config

# Build payload
PAYLOAD=$(build_payload)

if [[ "$DRY_RUN" == true ]]; then
    echo "=== Generated Payload (Dry Run) ==="
    echo "$PAYLOAD" | jq .
    echo ""
    echo "No request sent (dry-run mode)."
    exit 0
fi

# Confirm before proceeding
read -p "Do you want to proceed with onboarding? (y/n): " confirm
if [[ "$confirm" != "y" ]] && [[ "$confirm" != "Y" ]]; then
    echo "Onboarding cancelled."
    exit 0
fi

# Authenticate
authenticate

# Create model server
create_model_server "$PAYLOAD"
