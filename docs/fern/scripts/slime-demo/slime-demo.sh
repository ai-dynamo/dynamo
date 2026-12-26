#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ============================================================================
# Slime Integration Demo — cluster-free replay of the Slime integration pages:
# Slime trains Qwen3-0.6B with GRPO on GSM8K in a KubeRay RayJob while a Dynamo
# DynamoGraphDeployment serves its rollouts, for 3,000 steps. The waits are
# fast-forwarded, so the run plays in a little over two minutes.
# ============================================================================
#
# NOTHING here touches a cluster: no kubectl, no GPUs. Every "❯ kubectl ..."
# line is echoed as a prompt string, followed by canned output.
#
# The steps, resource names, and checks follow installation.mdx,
# serve-inference.mdx, and train.mdx in
# docs/fern/pages/use-cases/reinforcement-learning/slime/, with their
# inline manifests referred to by file name. Steps 1-4 (Pod names, timestamps,
# wait times) come from a 10-step run of that setup with Dynamo 1.6.1 and
# slimerl/slime:nightly-dev-20261027a-cu130. The loop and the chart (Steps 5
# and 6) come from the same setup run for 3,000 steps instead of 10, with a
# held-out eval (the 1,319 GSM8K test problems, one greedy answer each, every
# 20 steps, then every 50 after step 1,000) and checkpoints (--save, --load),
# in three RayJobs: steps 1-1,000; then on from the step-1,000 checkpoint until
# it stopped in step 2,635; then on from the step-2,600 checkpoint to 3,000.
# Its rewards, gradient norms, log-prob gaps, weight versions, evals, times,
# and request and reload counts come from that run's driver, frontend, and
# engine logs. Times are RayJob time: each RayJob from its creation to its
# end, the hours between them left out. The training log is condensed to its
# integration milestones, and the table shows steps 1-20, every 10th step to
# 100, then every 100th. The step count and the frames in between the recorded
# states of the fast-forwarded waits are approximate.
#
# Keep every line under 100 columns: the overview plays a 100-column
# recording, which shows larger text than a 120-column one.
#
# Deterministic: no randomness, fixed strings -> identical every recording.
# Runs on the macOS system bash (3.2).
#
# Record with:
#   ./record-slime-demo.sh
#
set -euo pipefail

# =============================================================================
# Timing knobs — tune total length here (target ~2 min)
# =============================================================================
AGE_TICK="${AGE_TICK:-0.045}"        # per-second frame while the setup Job or the engines start
LOOP_TICK="${LOOP_TICK:-0.1}"        # per frame of the 3,000-step loop
LOOP_HOLD="${LOOP_HOLD:-1.5}"        # on a new RayJob in the loop
LOOP_READ="${LOOP_READ:-4}"          # whole seconds on the lines after the loop, before the chart
CHART_HOLD="${CHART_HOLD:-4}"        # whole seconds on the accuracy chart
PAUSE_SHORT="${PAUSE_SHORT:-1.0}"
PAUSE_MED="${PAUSE_MED:-1.0}"
PAUSE_LONG="${PAUSE_LONG:-1.5}"      # static card hold (intro)
CLOSING_HOLD="${CLOSING_HOLD:-4}"    # whole seconds on the closing card before the loop restarts
CHAR_SPEED="${CHAR_SPEED:-0.012}"    # delay per typed chunk
FILE_CHUNK="${FILE_CHUNK:-3}"        # chars per chunk while typing a file body (commands type 1 at a time)
NAR_PAUSE="${NAR_PAUSE:-0.9}"        # pause before each narration line
CMD_PAUSE="${CMD_PAUSE:-0.8}"        # linger after a command finishes "typing"
PROMPT_PAUSE="${PROMPT_PAUSE:-0.8}"  # linger on an empty prompt before typing

# =============================================================================
# Palette: each escape picks a syntax role, not a hue
# =============================================================================
# The Slime Integration overview plays this recording with TerminalDemo's
# "fern-code" theme, which colors each ANSI slot the way Fern's code blocks
# color that role, in the site's light and dark mode. The two modes give some
# roles different hues: command names are purple in light mode and yellow in
# dark mode. apply-fern-code-theme.py embeds the dark colors for other players.
RULE='\033[0;30m'     # 0  step header rules
PROP='\033[0;31m'     # 1  Python attribute names
STR='\033[0;32m'      # 2  quoted strings; success
CMD='\033[0;33m'      # 3  command names
FUNC='\033[0;34m'     # 4  shell builtins and Python function names
DECL='\033[0;35m'     # 5  declaration keywords: export, async, def
OP='\033[0;36m'       # 6  operators and control keywords: | = for do import return
NAR='\033[0;37m'      # 7  narration and comments
DIM='\033[0;90m'      # 8  progress and fast-forward notes
NUM='\033[0;91m'      # 9  numbers called out in narration; in-progress status
ARG='\033[0;92m'      # 10 unquoted arguments and flags
PARAM='\033[0;93m'    # 11 Python parameters
CALLARG='\033[0;94m'  # 12 Python call arguments
QUOTE='\033[0;95m'    # 13 quote marks
PUNCT='\033[0;96m'    # 14 punctuation
PROMPT='\033[0;97m'   # 15 the prompt
BOLD='\033[1m'
NC='\033[0m'
OK="$STR"             # success marks share the string green
STATUS="$NUM"         # in-progress status shares the number color

# Table column formats, padded the way kubectl pads them (widest value + 3).
CRD_FMT='%-36s%s'
POD_FMT='%-32s%-8s%-10s%-11s%s'
DGD_FMT='%-15s%-8s%-10s%s'

# =============================================================================
# Helpers (same behavior as hero-demo.sh)
# =============================================================================
clear_screen() { printf '\033[H\033[2J\033[3J'; }

pause() { sleep "${1:-2}"; }

# Hold the screen for N seconds. The recording and the player cap idle gaps,
# so emit an invisible event (show cursor) every second to keep a longer hold.
hold() {
    local i
    for (( i=0; i<$1; i++ )); do
        sleep 1
        printf '\033[?25h'
    done
}

# Narration. Each line appears on its own after a beat.
narrate() {
    local line
    for line in "$@"; do
        pause "$NAR_PAUSE"
        echo -e "${NAR}# ${line}${NC}"
    done
}

# The cursor stays visible while text is typed and hides during in-place redraws.
cursor_show() { printf '\033[?25h'; }
cursor_hide() { printf '\033[?25l'; }

# -----------------------------------------------------------------------------
# Syntax highlighting. hl_bash and hl_python split one line into segments the
# way Fern's code blocks color bash and Python, appending each segment's text
# to SEG_TXT and its role's escape to SEG_COL.
# -----------------------------------------------------------------------------
SEG_TXT=()
SEG_COL=()
seg_reset() { SEG_TXT=(); SEG_COL=(); }
seg() { SEG_COL+=("$1"); SEG_TXT+=("$2"); }

# Bash state that carries across the lines of one command: inside "...",
# inside $( ) within it, whether the next word is a command name, and a role
# that the next word takes after for or export.
HB_DQ=0
HB_SUB=0
HB_CMD=1
HB_NEXT=""
hl_bash_reset() { HB_DQ=0; HB_SUB=0; HB_CMD=1; HB_NEXT=""; }

# Color one word of a command.
hl_bash_word() {
    local w="$1"
    if [[ "$HB_NEXT" == "var" ]]; then
        HB_NEXT=""
        seg "$NC" "$w"
        return 0
    fi
    if [[ "$HB_NEXT" == "assign" && "$w" == *=* ]]; then
        HB_NEXT=""
        seg "$NC" "${w%%=*}"; seg "$OP" "="; seg "$NC" "${w#*=}"
        return 0
    fi
    case "$w" in
        for) seg "$OP" "$w"; HB_CMD=0; HB_NEXT=var; return 0 ;;
        in|done) seg "$OP" "$w"; return 0 ;;
        do) seg "$OP" "$w"; HB_CMD=1; return 0 ;;
        export) seg "$DECL" "$w"; HB_CMD=0; HB_NEXT=assign; return 0 ;;
    esac
    if (( HB_CMD )); then
        HB_CMD=0
        case "$w" in
            echo|cd|test) seg "$FUNC" "$w" ;;
            *) seg "$CMD" "$w" ;;
        esac
    else
        seg "$ARG" "$w"
    fi
}

hl_bash() {
    local s="$1" n=${#1} i=0 j c
    while (( i < n )); do
        c=${s:i:1}
        if [[ "$c" == " " ]]; then
            j=$i
            while [[ "${s:j:1}" == " " ]]; do j=$((j + 1)); done
            seg "$NC" "${s:i:j-i}"; i=$j
            continue
        fi
        if (( HB_DQ && !HB_SUB )); then
            # Inside "...": variables, $( to open a command, or string text.
            if [[ "$c" == '"' ]]; then
                seg "$QUOTE" '"'; HB_DQ=0; i=$((i + 1))
            elif [[ "$c" == '$' && "${s:i+1:1}" == "(" ]]; then
                seg "$QUOTE" '$('; HB_SUB=1; HB_CMD=1; i=$((i + 2))
            elif [[ "$c" == '$' ]]; then
                j=$((i + 1))
                while [[ "${s:j:1}" =~ [A-Za-z0-9_] ]]; do j=$((j + 1)); done
                seg "$NC" "${s:i:j-i}"; i=$j
            else
                j=$i
                while (( j < n )) && [[ "${s:j:1}" != '"' && "${s:j:1}" != '$' ]]; do j=$((j + 1)); done
                seg "$STR" "${s:i:j-i}"; i=$j
            fi
            continue
        fi
        case "$c" in
            '"') seg "$QUOTE" '"'; HB_DQ=1; HB_CMD=0; i=$((i + 1)); continue ;;
            "'")
                j=$((i + 1))
                while (( j < n )) && [[ "${s:j:1}" != "'" ]]; do j=$((j + 1)); done
                seg "$QUOTE" "'"; seg "$STR" "${s:i+1:j-i-1}"; seg "$QUOTE" "'"
                HB_CMD=0; i=$((j + 1))
                continue ;;
            '|') seg "$OP" '|'; HB_CMD=1; i=$((i + 1)); continue ;;
            ';') seg "$PUNCT" ';'; HB_CMD=1; i=$((i + 1)); continue ;;
            ')') seg "$QUOTE" ')'; HB_SUB=0; i=$((i + 1)); continue ;;
            '\') seg "$NC" '\'; i=$((i + 1)); continue ;;
            '$')
                j=$((i + 1))
                while [[ "${s:j:1}" =~ [A-Za-z0-9_] ]]; do j=$((j + 1)); done
                seg "$NC" "${s:i:j-i}"; HB_CMD=0; i=$j
                continue ;;
        esac
        # A word runs to the next space, quote, operator, or variable.
        j=$i
        while (( j < n )); do
            case "${s:j:1}" in ' '|'"'|"'"|'|'|';'|')'|'$') break ;; esac
            j=$((j + 1))
        done
        hl_bash_word "${s:i:j-i}"
        i=$j
    done
}

# Color one line of Python. Each line of the demo's file is self-contained.
hl_python() {
    local s="$1" n=${#1} i=0 j c w prev next role
    local import_line=0 after_def=0 params=0 depth=0
    case "$s" in "import "*|"from "*) import_line=1 ;; esac
    while (( i < n )); do
        c=${s:i:1}
        if [[ "$c" == " " ]]; then
            j=$i
            while [[ "${s:j:1}" == " " ]]; do j=$((j + 1)); done
            seg "$NC" "${s:i:j-i}"; i=$j
            continue
        fi
        if [[ "$c" == '"' || "$c" == "'" ]]; then
            j=$((i + 1))
            while (( j < n )) && [[ "${s:j:1}" != "$c" ]]; do j=$((j + 1)); done
            seg "$QUOTE" "$c"; seg "$STR" "${s:i+1:j-i-1}"; seg "$QUOTE" "$c"
            i=$((j + 1))
            continue
        fi
        if [[ "$c" =~ [A-Za-z_] ]]; then
            j=$i
            while [[ "${s:j:1}" =~ [A-Za-z0-9_] ]]; do j=$((j + 1)); done
            w=${s:i:j-i}
            next=${s:j:1}
            prev=""
            (( i > 0 )) && prev=${s:i-1:1}
            case "$w" in
                import|from|as|return|await|if|else|for|in|with) role=$OP ;;
                async|def|class) role=$DECL; [[ "$w" == def ]] && after_def=1 ;;
                *)
                    if (( after_def )); then
                        role=$FUNC; after_def=0; params=1
                    elif (( params == 2 )); then
                        role=$PARAM
                    elif [[ "$prev" == "." ]] && (( !import_line )); then
                        if [[ "$next" == "(" ]]; then role=$FUNC; else role=$PROP; fi
                    elif [[ "$next" == "(" ]]; then
                        role=$FUNC
                    elif (( depth > 0 )); then
                        role=$CALLARG
                    else
                        role=$NC
                    fi ;;
            esac
            seg "$role" "$w"; i=$j
            continue
        fi
        case "$c" in
            '(')
                if (( params == 1 )); then params=2; else depth=$((depth + 1)); fi
                seg "$PUNCT" "$c" ;;
            ')')
                if (( params == 2 )); then params=0; else depth=$((depth - 1)); fi
                seg "$PUNCT" "$c" ;;
            '=') seg "$OP" "$c" ;;
            *) seg "$PUNCT" "$c" ;;
        esac
        i=$((i + 1))
    done
}

# Type the segments, sleeping after every $1 characters (default 1).
type_segments() {
    local chunk="${1:-1}" k i t count=0
    cursor_show
    for (( k=0; k<${#SEG_TXT[@]}; k++ )); do
        t=${SEG_TXT[$k]}
        printf '%b' "${SEG_COL[$k]}"
        for (( i=0; i<${#t}; i++ )); do
            printf '%s' "${t:i:1}"
            count=$((count + 1))
            if (( count % chunk == 0 )); then sleep "$CHAR_SPEED"; fi
        done
    done
    printf '%b' "$NC"
}

# Print the segments at once.
print_segments() {
    local k
    for (( k=0; k<${#SEG_TXT[@]}; k++ )); do
        printf '%b%s' "${SEG_COL[$k]}" "${SEG_TXT[$k]}"
    done
    printf '%b' "$NC"
}

# A shell command: draw the prompt, linger, type the command, linger.
# $2 = optional comment printed after the command.
show_command() {
    cursor_show
    printf '%b ' "${PROMPT}❯${NC}"
    pause "$PROMPT_PAUSE"
    seg_reset; hl_bash_reset; hl_bash "$1"
    type_segments
    if [[ -n "${2:-}" ]]; then
        printf '%b' "${NAR}${2}${NC}"
    fi
    printf '\n'
    cursor_hide
    pause "$CMD_PAUSE"
}

# A command that spans several lines: the first line follows the prompt and
# each continuation line is typed below it.
show_command_lines() {
    cursor_show
    printf '%b ' "${PROMPT}❯${NC}"
    pause "$PROMPT_PAUSE"
    hl_bash_reset
    local line
    for line in "$@"; do
        seg_reset; hl_bash "$line"
        type_segments
        printf '\n'
        cursor_hide
    done
    pause "$CMD_PAUSE"
}

# The same prompt line, printed at once. Used to re-pin a command after a hard cut.
print_command() {
    printf '%b ' "${PROMPT}❯${NC}"
    seg_reset; hl_bash_reset; hl_bash "$1"
    print_segments
    printf '%b\n' "${2:+${NAR}${2}${NC}}"
}

# Step header with two leading blank lines to separate it from the prior beat.
step_header() {
    echo ""
    echo ""
    step_header_bars "$1" "$2"
}

# Header with no leading blank lines, for watch beats that pin it to the top row.
step_header_bars() {
    local emoji="$1" title="$2"
    echo -e "${RULE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "  ${BOLD}${emoji} ${title}${NC}"
    echo -e "${RULE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
}

# "Create a file": type `vim <file>` at the prompt, then type the file body.
type_file() {
    local file="$1" body="$2" line
    cursor_show
    printf '%b ' "${PROMPT}❯${NC}"
    pause "$PROMPT_PAUSE"
    seg_reset; hl_bash_reset; hl_bash "vim ${file}"
    type_segments
    printf '\n'
    cursor_hide
    pause "$CMD_PAUSE"
    while IFS= read -r line; do
        seg_reset; hl_python "$line"
        type_segments "$FILE_CHUNK"
        printf '\n'
        cursor_hide
    done <<< "$body"
    pause "$CMD_PAUSE"
}

# kubectl's AGE format (HumanDuration): seconds below 2 minutes, then XmYs.
# Sets AGE_STR instead of printing, so redraw loops don't spawn subshells.
fmt_age() {
    local s="$1"
    if (( s < 120 )); then
        AGE_STR="${s}s"
    elif (( s % 60 == 0 )); then
        AGE_STR="$(( s / 60 ))m"
    else
        AGE_STR="$(( s / 60 ))m$(( s % 60 ))s"
    fi
}

# In-place redraw: move the cursor up N lines so the next frame overwrites the
# last one. Every line is printed with el, which erases the old line first.
move_up() { printf '\033[%dA' "$1"; }
el() { printf '\033[K%b\n' "$1"; }

# =============================================================================
# Canned data (from the recorded run)
# =============================================================================
DYNAMO_GENERATE_PY='import copy
import os
from urllib.parse import urlsplit

from slime.rollout.sglang_streaming_rollout import generate_streaming as slime_generate_streaming

async def generate_streaming(args, sample, sampling_params):
    frontend = urlsplit(os.environ["DYNAMO_ROLLOUT_URL"])
    frontend_args = copy.copy(args)
    frontend_args.sglang_router_ip = frontend.hostname
    frontend_args.sglang_router_port = frontend.port
    return await slime_generate_streaming(frontend_args, sample, sampling_params)

generate_streaming.abort_mode = "request"'

# DGD Pods and the second after the apply at which each one turns ready.
POD_NAMES=(slime-sglang-0-frontend-bg7cd slime-sglang-0-worker-0-gsmhv slime-sglang-0-worker-1-smkj7)
POD_READY_T=(9 66 68)

# The 3,000-step run, from its driver, frontend, and engine logs. Times are seconds of RayJob time:
# each of the three RayJobs from its creation to its end, the hours between them left out.
LOOP_ENGINES_T=49     # Slime reads /server_info from both engines
LOOP_SYNC0_T=87       # v1, the starting weights, loaded by both engines
LOOP_EVAL0_T=108      # the held-out eval of the base model ends
LOOP_EVAL0="57.8%"
LOOP_EVAL20_T=250     # the eval after step 20 ends (the slow gears stop here)
LOOP_JOB_T=(0 9150 22549)   # each RayJob's creation
LOOP_END_T=26132     # the third RayJob ends
LOOP_PHASE_ROLL=(109 121 127)    # steps 1-3: rollout done
LOOP_PHASE_TRAIN=(116 122 128)   # steps 1-3: training done
# Rows the table shows: steps 1-20, every 10th to 100, every 100th to 3,000. Per row: when its
# weight sync ended, reward, grad norm, logprob gap, the version both engines loaded, and the
# held-out eval after it (-: none) and when that ended.
ROW_STEP=(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 30 40 50 60 70 80 90 100 200 300 400
  500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000 2100 2200 2300 2400
  2500 2600 2700 2800 2900 3000)
ROW_T=(118 124 131 136 142 149 156 162 168 174 182 187 193 198 203 209 214 221 226 232 306 365 447
  512 601 668 757 840 1679 2542 3470 4412 5347 6303 7290 8205 9109 10054 10870 11678 12456 13265
  14082 14901 15726 16540 17349 18163 18967 19766 20559 21397 22237 23487 24356 25215 26086)
ROW_REWARD=(0.750 0.469 0.547 0.641 0.609 0.531 0.453 0.609 0.531 0.672 0.703 0.641 0.562 0.766
  0.797 0.422 0.844 0.500 0.453 0.500 0.594 0.688 0.656 0.469 0.656 0.641 0.578 0.547 0.797 0.891
  0.812 0.734 0.547 0.828 0.969 0.719 0.812 0.688 0.953 0.891 0.875 0.938 0.719 0.828 0.844 0.688
  0.875 0.750 0.953 0.953 1.000 0.844 0.844 0.984 0.984 0.797 0.875)
ROW_GRAD=(1.81 1.76 1.68 2.04 1.97 2.46 2.14 2.61 1.68 1.86 1.08 2.12 2.09 2.08 2.06 1.19 1.76
  2.08 1.71 1.95 1.86 1.65 1.69 1.35 1.43 1.53 1.15 1.27 1.06 1.16 0.95 0.94 1.59 0.61 1.10 0.79
  1.10 1.13 1.04 1.71 0.00 0.68 1.32 0.77 0.90 1.17 0.00 0.00 0.89 0.96 0.00 0.77 0.91 0.70 0.46
  0.59 0.57)
ROW_GAP=(0.0096 0.0102 0.0107 0.0112 0.0108 0.0127 0.0115 0.0115 0.0105 0.0095 0.0088 0.0093
  0.0112 0.0102 0.0103 0.0110 0.0084 0.0117 0.0114 0.0109 0.0104 0.0106 0.0101 0.0116 0.0123
  0.0109 0.0108 0.0108 0.0097 0.0112 0.0133 0.0124 0.0147 0.0103 0.0099 0.0102 0.0103 0.0113
  0.0111 0.0107 0.0109 0.0103 0.0135 0.0119 0.0116 0.0129 0.0114 0.0121 0.0111 0.0096 0.0116
  0.0121 0.0113 0.0106 0.0096 0.0096 0.0091)
ROW_VER=(2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 31 41 51 61 71 81 91 101 201 301 401
  501 601 701 801 901 1001 101 201 301 401 501 601 701 801 901 1001 1101 1201 1301 1401 1501 1601
  101 201 301 401)
ROW_EVAL=(- - - - - - - - - - - - - - - - - - - 60.6 - 63.5 - 65.9 - 67.3 - 68.2 71.4 72.3 74.8
  74.9 76.6 77.9 78.1 77.5 77.6 78.8 78.8 80.8 80.7 79.8 81.7 81.2 79.9 80.2 81.4 81.3 81.6 81.0
  81.9 81.0 81.4 83.0 82.0 81.5 81.8)
ROW_EVAL_T=(0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 250 0 386 0 533 0 690 0 863 1704 2571 3504 4445
  5376 6343 7320 8234 9138 10083 10897 11703 12484 13295 14112 14930 15753 16567 17378 18191 18993
  19791 20587 21428 22270 23522 24390 25251 26121)
ROW_START=(108 118 124)   # steps 1-3 start (shown with their phases)
NOTE_T=(9150 22542)
NOTE_TXT=(
    "↻ RayJob 2 resumes from the checkpoint after step 1,000; versions count from v1 again"
    "↻ RayJob 2 stopped in step 2,635; RayJob 3 resumes from the checkpoint after step 2,600"
)
# Progress anchors (clock, steps behind the engines' weights); frames in between interpolate.
ANCHOR_T=(0 87 118 124 131 136 142 149 156 162 168 174 182 187 193 198 203 209 214 221 226 232 306
  365 447 512 601 668 757 840 1679 2542 3470 4412 5347 6303 7290 8205 9109 9150 9269 10054 10870
  11678 12456 13265 14082 14901 15726 16540 17349 18163 18967 19766 20559 21397 22237 22533 22542
  22549 22675 23487 24356 25215 26086 26132)
ANCHOR_DONE=(0 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 30 40 50 60 70 80 90 100 200
  300 400 500 600 700 800 900 1000 1000 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000
  2100 2200 2300 2400 2500 2600 2634 2634 2600 2600 2700 2800 2900 3000 3000)
# Held-out accuracy every 100 steps, 0 to 3,000 (tenths of a percent): the chart.
CHART_ACC=(578 682 714 723 748 749 766 779 781 775 776 788 788 808 807 798 817 812 799 802 814 813
  816 810 819 810 814 830 820 815 818)
LOOP_JOB_ID='slime-grpo-hgpz4'    # the third RayJob's Ray job, as its submitter logged it
LOOP_END_HMS="7:15:32"
LOOP_END_WORDS="7 h 15 min"
LOOP_REQUESTS="314,269"    # through the frontend: 131,269 (first DGD) + 183,000 (second)
LOOP_LOADS="3,037"     # weight versions each engine loaded, every RayJob from v1
LOOP_GAP_RANGE="0.007–0.015"   # logprob gap over all 3,034 steps run
CHART_AT_1000="77.6%"
CHART_AT_3000="81.8%"

# =============================================================================
# Beat 0 — Intro (loop-safe start frame)
# =============================================================================
beat0_intro() {
    clear_screen
    step_header "🚀" "Let's train Qwen3-0.6B with Slime and Dynamo!"
    # Reveal the loop segment by segment, with the arrows in bold white.
    local arrow="${NC}${BOLD} → ${NC}"
    pause "$NAR_PAUSE"
    printf '%b# Each step: Dynamo serves the rollouts%b' "$NAR" "$NC"; sleep 0.5
    printf '%b' "$arrow"; sleep 0.5
    printf '%bSlime trains on them%b' "$NAR" "$NC"; sleep 0.5
    printf '%b' "$arrow"; sleep 0.5
    printf '%bthe new weights sync back.%b\n' "$NAR" "$NC"
    narrate "GRPO on GSM8K, 3,000 steps, ${NUM}${BOLD}3 GPUs${NC}${NAR}: 2 SGLang engines in Dynamo, 1 Megatron-LM trainer on KubeRay."
    pause "$PAUSE_LONG"
}

# =============================================================================
# Beat 1 — Stage the model and data on a shared volume
# =============================================================================
SETUP_H=2
setup_render() {  # seconds since the Job started
    local t="$1" status
    fmt_age "$t"
    if (( t < 25 )); then
        status="Downloading Qwen/Qwen3-0.6B and zhuzilin/gsm8k from Hugging Face..."
    elif (( t < 85 )); then
        status="Converting the checkpoint to torch_dist on 1 GPU..."
    else
        status="Creating /data/weight-updates for the weight syncs..."
    fi
    el "   ${STATUS}▸ ${status}${NC}"
    el "  ${DIM}⏩ fast-forwarding · ${AGE_STR} elapsed${NC}"
}

beat1_stage_data() {
    step_header "📦" "Step 1: Stage the Model and Data"
    narrate "Prerequisites: the Dynamo platform and the KubeRay operator, both installed with Helm."
    echo ""
    show_command "kubectl get crd dynamographdeployments.nvidia.com rayjobs.ray.io"
    printf "${CRD_FMT}\n" "NAME" "CREATED AT"
    printf "${CRD_FMT}\n" "dynamographdeployments.nvidia.com" "2026-07-01T15:17:29Z"
    printf "${CRD_FMT}\n" "rayjobs.ray.io" "2026-07-09T18:47:32Z"
    echo ""
    narrate "The trainer and both engines share one ReadWriteMany volume, mounted at /data."
    echo ""
    show_command 'export NAMESPACE=slime-dynamo'
    show_command 'kubectl create namespace $NAMESPACE'
    echo "namespace/slime-dynamo created"
    echo ""
    narrate "A one-time Job downloads Qwen3-0.6B and GSM8K, then converts the checkpoint to torch_dist:" \
            "Megatron-LM loads its own checkpoint formats, not Hugging Face ones."
    echo ""
    show_command 'kubectl apply -n $NAMESPACE -f slime-data.yaml -f slime-setup.yaml'
    echo "persistentvolumeclaim/slime-data created"
    echo "job.batch/slime-setup created"
    pause "$PAUSE_SHORT"
    show_command 'kubectl wait -n $NAMESPACE --for=condition=complete job/slime-setup --timeout=30m'

    cursor_hide
    local t first=1
    for (( t=0; t<=90; t++ )); do
        if (( first )); then first=0; else move_up "$SETUP_H"; fi
        setup_render "$t"
        sleep "$AGE_TICK"
    done
    move_up "$SETUP_H"
    el "job.batch/slime-setup condition met"
    printf '\033[K'
    cursor_show
    pause "$PAUSE_SHORT"

    show_command 'kubectl logs -n $NAMESPACE job/slime-setup --tail=6'
    echo "/data/datasets:"
    echo "gsm8k"
    echo ""
    echo "/data/models:"
    echo "Qwen3-0.6B"
    echo "Qwen3-0.6B_torch_dist"
    echo ""
    narrate "SGLang serves the Hugging Face checkpoint. The trainer starts from the torch_dist copy."
    pause "$PAUSE_MED"
}

# =============================================================================
# Beat 2 — Dynamo serves the rollouts: a DGD with two SGLang engines
# =============================================================================
# WATCH_H must equal the number of lines pods_render() emits.
WATCH_H=8
pods_render() {  # seconds since the DGD was applied
    local t="$1" i ready line
    fmt_age "$t"
    printf -v line "$POD_FMT" "NAME" "READY" "STATUS" "RESTARTS" "AGE"
    el "$line"
    for i in 0 1 2; do
        ready="0/1"
        if (( t >= ${POD_READY_T[$i]} )); then ready="1/1"; fi
        printf -v line "$POD_FMT" "${POD_NAMES[$i]}" "$ready" "Running" "0" "$AGE_STR"
        el "$line"
    done
    el ""
    if (( t >= ${POD_READY_T[2]} )); then
        el "   ${OK}✅ All 3 Pods ready: both engines can generate${NC}"
    else
        el "   ${STATUS}▸ Engines loading Qwen3-0.6B from /data${NC} — ready once /health_generate succeeds"
    fi
    el ""
    el "  ${DIM}⏩ fast-forwarding · ${AGE_STR} elapsed${NC}"
}

beat2_serve_rollouts() {
    step_header "🚀" "Step 2: Serve Rollouts with Dynamo"
    narrate "A DynamoGraphDeployment (DGD) runs a Dynamo frontend and two SGLang engines, one GPU each." \
            "Each engine is stock sglang.launch_server. Dynamo's sidecar registers it with the frontend." \
            "One Service per engine exposes SGLang's own API on port 30000 for Slime's weight updates."
    echo ""
    show_command 'kubectl apply -n $NAMESPACE -f slime-sglang.yaml'
    echo "service/slime-sglang-engine-0 created"
    echo "service/slime-sglang-engine-1 created"
    echo "dynamographdeployment.nvidia.com/slime-sglang created"
    pause "$PAUSE_SHORT"

    local title="Step 2: Serve Rollouts with Dynamo"
    local cmd='watch kubectl get pods -n $NAMESPACE -l dynamo.nvidia.com/slime-role'
    local n1="Fast-forwarding while both engines load the model..."
    echo ""
    narrate "$n1"
    echo ""
    show_command "$cmd"

    # Hard cut: pin the header, narration, and command to the top.
    clear_screen
    step_header_bars "🚀" "$title"
    echo -e "${NAR}# ${n1}${NC}"
    echo ""
    print_command "$cmd"
    echo ""
    cursor_hide

    local t first=1
    for (( t=4; t<=70; t++ )); do
        if (( first )); then first=0; else move_up "$WATCH_H"; fi
        pods_render "$t"
        sleep "$AGE_TICK"
    done
    cursor_show
    pause "$PAUSE_SHORT"

    show_command 'kubectl get dgd -n $NAMESPACE slime-sglang'
    printf "${DGD_FMT}\n" "NAME" "READY" "BACKEND" "AGE"
    printf "${DGD_FMT}\n" "slime-sglang" "True" "sglang" "72s"
    echo ""
    narrate "The worker probes call /health_generate, so Ready means both engines can generate."
    pause "$PAUSE_MED"
}

# =============================================================================
# Beat 3 — The custom functions that point Slime at Dynamo
# =============================================================================
beat3_custom_functions() {
    step_header "🧩" "Step 3: Send Slime's Rollouts to Dynamo"
    narrate "Slime loads custom functions. This one sends every rollout request to the Dynamo frontend:"
    echo ""
    pause "$PAUSE_SHORT"
    type_file "dynamo_generate.py" "$DYNAMO_GENERATE_PY"
    echo ""
    narrate "A second one, weight_permissions.py, makes each weight update readable by the non-root engines."
    echo ""
    show_command_lines 'kubectl create configmap slime-functions -n $NAMESPACE \' \
                       '    --from-file=dynamo_generate.py --from-file=weight_permissions.py'
    echo "configmap/slime-functions created"
    pause "$PAUSE_MED"
}

# =============================================================================
# Beat 4 — Slime trains in a KubeRay RayJob
# =============================================================================
beat4_rayjob() {
    step_header "🧠" "Step 4: Train with Megatron-LM on KubeRay"
    narrate "A KubeRay RayJob runs Slime's train.py, with one GPU on the Ray head for Megatron-LM." \
            "These train.py flags swap the engines Slime would launch for the two Dynamo engines:"
    echo ""
    show_command "grep -E 'external-engine|generate-function|update-weight' slime-grpo.yaml"
    echo "    --rollout-external-engine-addrs slime-sglang-engine-0:30000 slime-sglang-engine-1:30000"
    echo "    --custom-generate-function-path dynamo_generate.generate_streaming"
    echo "    --update-weight-transport disk"
    echo "    --update-weight-disk-dir /data/weight-updates"
    echo "    --custom-update-weight-post-write-path weight_permissions.make_weights_readable"
    echo ""
    narrate "Use the DGD's engines · send rollouts to the Dynamo frontend · sync weights as files on /data"
    echo ""
    narrate "This replay trains for 3,000 steps, not the tutorial's 10 (--num-rollout), with a held-out eval:" \
            "GSM8K's 1,319 test problems, every 20 to 50 steps (--eval-prompt-data, --eval-interval)."
    echo ""
    show_command 'kubectl apply -n $NAMESPACE -f slime-grpo.yaml'
    echo "rayjob.ray.io/slime-grpo created"
    echo ""
    narrate "KubeRay starts the Ray head, then a submitter Pod runs ray job submit with the entrypoint."
    echo ""
    show_command "kubectl get pods -n \$NAMESPACE | grep -E 'NAME|slime-grpo'"
    echo "NAME                            READY   STATUS      RESTARTS   AGE"
    echo "slime-grpo-2cn5s                1/1     Running     0          5s"
    echo "slime-grpo-6gsc7-head-dk4s9     1/1     Running     0          19s"
    pause "$PAUSE_MED"
}

# =============================================================================
# Beat 5 — The RL loop: rollout → train → sync, 3,000 times (centerpiece)
# =============================================================================
# A table that scrolls under two milestone lines, with a progress bar and the
# RayJob time below it, redrawn in place: only changed lines are rewritten.
# LOOP_H MUST equal the number of lines loop_render() emits: 2 milestone lines
# + blank + header + "···" + LOOP_ROWS rows + blank + bar + status = 16. With
# the 8 pinned lines above it, that fills 24 of 25 rows.
LOOP_ROWS=8
LOOP_H=16
LOOP_BAR_W=60
BARC='\033[0;38;2;118;185;0m'   # the progress bar: green in both modes
EVC='\033[0;38;2;57;135;229m'   # held-out accuracy: blue in both modes
EIGHTHS=("" "▏" "▎" "▍" "▌" "▋" "▊" "▉")

# Gears: each runs until a time on the RayJob clock, at a speed (RayJob seconds
# per second of replay), with one table row per STRIDE steps. The first steps
# play slowly enough to see each phase; then the clock speeds up.
GEAR_UNTIL=("$LOOP_EVAL0_T" "${ROW_T[2]}" "$LOOP_EVAL20_T" "${ROW_T[27]}" "$LOOP_END_T")
GEAR_SPEED=(60 8 60 300 3000)
GEAR_STRIDE=(1 1 1 10 100)

# REP: the character $1, $2 times.
rep() {
    local n="$2" s=""
    while (( n > 0 )); do s+="$1"; n=$(( n - 1 )); done
    REP=$s
}

# COMMAS: $1 with thousands separators.
commas() {
    local n="$1" out=""
    while (( n >= 1000 )); do
        printf -v out ',%03d%s' $(( n % 1000 )) "$out"
        n=$(( n / 1000 ))
    done
    COMMAS="${n}${out}"
}

# The table's rows and notes in the order they appear. LOG_ROW holds a row
# index, or -1 - n for note n. Steps 1-3 appear when they start, the rest when
# their weight sync ends.
LOG_T=()
LOG_ROW=()
build_log() {
    local j=0 n=0 tj tn rows=${#ROW_STEP[@]} notes=${#NOTE_T[@]}
    LOG_T=(); LOG_ROW=()
    while (( j < rows || n < notes )); do
        tj=999999; tn=999999
        if (( j < 3 )); then tj=${ROW_START[j]}; elif (( j < rows )); then tj=${ROW_T[j]}; fi
        if (( n < notes )); then tn=${NOTE_T[n]}; fi
        if (( tn < tj )); then
            LOG_T+=("$tn"); LOG_ROW+=($(( -1 - n ))); n=$(( n + 1 ))
        else
            LOG_T+=("$tj"); LOG_ROW+=("$j"); j=$(( j + 1 ))
        fi
    done
}

loop_milestones() {  # t: seconds on the RayJob clock
    local t="$1"
    if (( t >= LOOP_ENGINES_T )); then
        fl "  ${OK}✓${NC} Slime attached to the Dynamo engines: slime-sglang-engine-0:30000, slime-sglang-engine-1:30000"
    else
        fl "  ${DIM}▸ Ray starts Slime's driver and the Megatron-LM trainer on the head Pod...${NC}"
    fi
    if (( t >= LOOP_EVAL0_T )); then
        fl "  ${OK}✓${NC} Initial weight sync: v1 → both engines · held-out eval before training: ${EVC}${LOOP_EVAL0}${NC}"
    elif (( t >= LOOP_SYNC0_T )); then
        fl "  ${OK}✓${NC} Initial weight sync: v1 → both engines · ${DIM}held-out eval before training...${NC}"
    elif (( t >= LOOP_ENGINES_T )); then
        fl "  ${DIM}▸ Loading the torch_dist checkpoint, then syncing it to both engines...${NC}"
    else
        fl ""
    fi
}

loop_row() {  # j t: row j as it stood at second t (steps 1-3 show their phases)
    local j="$1" t="$2" c1 c2 sync ev="" line
    commas "${ROW_STEP[j]}"
    c1="64 samples, reward ${ROW_REWARD[j]}"
    c2="grad norm ${ROW_GRAD[j]}, logprob gap ${ROW_GAP[j]}"
    sync="v${ROW_VER[j]} → both engines"
    if (( j < 3 )) && (( t < ${LOOP_PHASE_ROLL[j]} )); then
        printf -v line '  %-7s%s' "$COMMAS" "${DIM}generating...${NC}"
    elif (( j < 3 )) && (( t < ${LOOP_PHASE_TRAIN[j]} )); then
        printf -v line '  %-7s%-26s%s' "$COMMAS" "$c1" "${DIM}training...${NC}"
    elif (( t < ${ROW_T[j]} )); then
        printf -v line '  %-7s%-26s%-36s%s' "$COMMAS" "$c1" "$c2" "${DIM}writing v${ROW_VER[j]}...${NC}"
    else
        if [[ "${ROW_EVAL[j]}" != "-" ]] && (( t >= ${ROW_EVAL_T[j]} )); then
            ev="${EVC}${ROW_EVAL[j]}%${NC}"
        fi
        # The sync text holds one → (3 bytes, 1 column): 24 bytes pad it to 22 columns.
        printf -v line '  %-7s%-26s%-36s%s%-24s%s%s' "$COMMAS" "$c1" "$c2" "$OK" "$sync" "$NC" "$ev"
    fi
    fl "$line"
}

loop_render() {  # c g: the frame at c tenths of a second on the RayJob clock, in gear g
    local c="$1" g="$2" t=$(( $1 / 10 )) n first k e job=1 rows hms header done e8 full part rest bar
    loop_milestones "$t"
    fl ""
    printf -v header '  %-7s%-26s%-36s%-22s%s' "STEP" "ROLLOUTS (Dynamo)" "TRAINING (Megatron-LM)" \
        "WEIGHT SYNC (disk)" "EVAL"
    fl "${BOLD}${header}${NC}"
    # Rows on the table so far (time only grows, so the count does too).
    while (( LOOP_N < ${#LOG_T[@]} )) && (( LOG_T[LOOP_N] <= t )); do LOOP_N=$(( LOOP_N + 1 )); done
    n=$LOOP_N
    first=$(( n - LOOP_ROWS ))
    if (( first > 0 )); then fl "  ${DIM}···${NC}"; else first=0; fl ""; fi
    for (( k=first; k<n; k++ )); do
        e=${LOG_ROW[k]}
        if (( e >= 0 )); then loop_row "$e" "$t"; else fl "  ${BOLD}${NOTE_TXT[$(( -1 - e ))]}${NC}"; fi
    done
    for (( k=n-first; k<LOOP_ROWS; k++ )); do fl ""; done
    fl ""
    # Progress: the steps behind the engines' weights, between two anchors.
    while (( LOOP_AK + 1 < ${#ANCHOR_T[@]} )) && (( ANCHOR_T[LOOP_AK + 1] <= t )); do
        LOOP_AK=$(( LOOP_AK + 1 ))
    done
    k=$LOOP_AK
    done=${ANCHOR_DONE[k]}
    if (( k + 1 < ${#ANCHOR_T[@]} )) && (( ANCHOR_DONE[k + 1] > done )); then
        done=$(( done + (ANCHOR_DONE[k + 1] - done) * (c - ANCHOR_T[k] * 10)
                 / ((ANCHOR_T[k + 1] - ANCHOR_T[k]) * 10) ))
    fi
    e8=$(( done * LOOP_BAR_W * 8 / 3000 ))
    full=$(( e8 / 8 )); part=$(( e8 % 8 ))
    rep '█' "$full"; bar=$REP
    rest=$(( LOOP_BAR_W - full ))
    if (( part > 0 )); then bar+=${EIGHTHS[part]}; rest=$(( rest - 1 )); fi
    rep '░' "$rest"
    commas "$done"
    fl "  ${BARC}${bar}${NC}${DIM}${REP}${NC}  ${BOLD}${COMMAS}${NC} / 3,000 steps"
    if (( t >= LOOP_END_T )); then
        fl "  ${OK}✅ Job '${LOOP_JOB_ID}' succeeded · all 3,000 steps in ${LOOP_END_HMS} of RayJob time${NC}"
        return 0
    fi
    if (( t >= LOOP_JOB_T[2] )); then job=3; elif (( t >= LOOP_JOB_T[1] )); then job=2; fi
    if (( GEAR_STRIDE[g] == 1 )); then rows="a row per step"; else rows="a row per ${GEAR_STRIDE[g]} steps"; fi
    printf -v hms '%d:%02d:%02d' $(( t / 3600 )) $(( t % 3600 / 60 )) $(( t % 60 ))
    commas "${GEAR_SPEED[g]}"
    fl "  ${DIM}⏩ fast-forwarding ×${COMMAS} · ${rows} · ${hms} elapsed · RayJob ${job} of 3${NC}"
}

# A frame: FRAME holds its lines; frame_draw rewrites only the lines that
# changed since the last frame (the frame keeps one height, LOOP_H).
FRAME=()
PREV=()
fl() { FRAME+=("$1"); }
frame_draw() {
    local k first=-1 h=${#FRAME[@]}
    if (( ${#PREV[@]} == 0 )); then
        for (( k=0; k<h; k++ )); do el "${FRAME[k]}"; done
    else
        for (( k=0; k<h; k++ )); do
            if [[ "${FRAME[k]}" != "${PREV[k]}" ]]; then first=$k; break; fi
        done
        if (( first >= 0 )); then
            move_up $(( h - first ))
            for (( k=first; k<h; k++ )); do
                if [[ "${FRAME[k]}" != "${PREV[k]}" ]]; then el "${FRAME[k]}"; else printf '\n'; fi
            done
        fi
    fi
    PREV=("${FRAME[@]}")
}

beat5_rl_loop() {
    local title="Step 5: Rollout → Train → Sync, 3,000 Times"
    local cmd='kubectl logs -n $NAMESPACE -f job/slime-grpo'
    local note="   # condensed to the integration milestones"
    local n1="Each step: 64 rollouts through Dynamo → one training step → new weights loaded by both engines."

    step_header "🔁" "$title"
    narrate "$n1"
    echo ""
    show_command "$cmd" "$note"

    # Hard cut: pin the header, narration, and command to the top.
    clear_screen
    step_header_bars "🔁" "$title"
    echo -e "${NAR}# ${n1}${NC}"
    echo ""
    print_command "$cmd" "$note"
    echo ""
    cursor_hide

    build_log
    local c=0 g=0 end=$(( LOOP_END_T * 10 )) next stop nh=0 wait
    LOOP_N=0; LOOP_AK=0; PREV=()
    while :; do
        while (( g < 4 )) && (( c >= GEAR_UNTIL[g] * 10 )); do g=$(( g + 1 )); done
        FRAME=()
        loop_render "$c" "$g"
        frame_draw
        if (( c >= end )); then break; fi
        wait=$LOOP_TICK
        if (( nh < ${#NOTE_T[@]} )) && (( c == NOTE_T[nh] * 10 )); then
            wait=$LOOP_HOLD; nh=$(( nh + 1 ))
        fi
        sleep "$wait"
        # The next frame, stopping exactly at a gear change or a note.
        next=$(( c + GEAR_SPEED[g] ))
        stop=$(( GEAR_UNTIL[g] * 10 ))
        if (( nh < ${#NOTE_T[@]} )) && (( NOTE_T[nh] * 10 < stop )); then stop=$(( NOTE_T[nh] * 10 )); fi
        if (( next > stop )); then next=$stop; fi
        c=$next
    done
    cursor_show
    pause "$PAUSE_MED"
    echo ""
    narrate "Three RayJobs, each resuming from the last one's checkpoint (--save, --load), ${LOOP_END_WORDS} in all." \
            "Dynamo routed all ${NUM}${BOLD}${LOOP_REQUESTS}${NC}${NAR} requests, half to each engine; each loaded ${LOOP_LOADS} weight versions." \
            "Logprob gap ${LOOP_GAP_RANGE} at every step: a sanity check that no engine was left on older weights." \
            "Grad norm 0.00: every problem got 8 right or 8 wrong samples, so GRPO had nothing to learn."
    hold "$LOOP_READ"
}

# =============================================================================
# Beat 6 — What the model learned: held-out accuracy every 100 steps, one dot
# per eval on an axis from 55% to 85% (half a row per 1.25 points), with
# gridlines every 5% and the values under the step labels.
# =============================================================================
CHART_LO=550     # tenths of a percent at the bottom row's base
CHART_ROWS=12    # 2.5 points per row
CHART_X0=8       # the first dot's column; one dot every CHART_PITCH columns
CHART_PITCH=3
CHART_W=99

# chart_labels STEPS... -> LABELS: a 99-column line with each text centered
# under its dot, skipped where it would touch a text already placed.
chart_labels() {
    local word="$1" kind="$2" s k text c len line
    printf -v line '%-99s' "  ${word}"
    for s in 0 100 500 1000 1500 2000 2500 3000; do
        k=$(( s / 100 ))
        if [[ "$kind" == step ]]; then commas "$s"; text=$COMMAS; else
            text="$(( CHART_ACC[k] / 10 )).$(( CHART_ACC[k] % 10 ))"; fi
        len=${#text}
        c=$(( CHART_X0 + k * CHART_PITCH - len / 2 ))
        if (( c < 7 )); then c=7; fi
        if (( c > CHART_W - len )); then c=$(( CHART_W - len )); fi
        if [[ "${line:c-1:len+2}" =~ ^\ +$ ]]; then
            line="${line:0:c}${text}${line:c+len}"
        fi
    done
    LABELS="${line%"${line##*[! ]}"}"
}

chart_draw() {
    local r k v lvl label fill col x line
    echo -e "  ${BOLD}Held-out accuracy (GSM8K test, greedy), every 100 steps${NC}  (axis from 55% to 85%, not from zero)"
    for (( r=CHART_ROWS-1; r>=0; r-- )); do
        if (( r % 2 == 0 )); then
            label="$(( (CHART_LO + r * 25) / 10 ))%"; fill="▁"
        else
            label=""; fill=" "
        fi
        printf -v line '  %4s ' "$label"
        col=7
        for (( k=0; k<${#CHART_ACC[@]}; k++ )); do
            x=$(( CHART_X0 + k * CHART_PITCH ))
            rep "$fill" $(( x - col ))
            line+="${RULE}${REP}${NC}"
            lvl=$(( (CHART_ACC[k] - CHART_LO) * 2 / 25 ))
            if (( lvl > 2 * CHART_ROWS - 1 )); then lvl=$(( 2 * CHART_ROWS - 1 )); fi
            if (( lvl / 2 == r )); then
                if (( lvl % 2 )); then line+="${EVC}▀${NC}"; else line+="${EVC}▄${NC}"; fi
            else
                line+="${RULE}${fill}${NC}"
            fi
            col=$(( x + 1 ))
        done
        echo -e "$line"
    done
    chart_labels eval value; echo "$LABELS"
    chart_labels step step; echo "$LABELS"
}

beat6_chart() {
    local title="Step 6: Measure What It Learned"
    clear_screen
    step_header_bars "📈" "$title"
    narrate "The held-out eval: the share of GSM8K's 1,319 test problems answered right, every 100 steps:"
    echo ""
    chart_draw
    hold "$CHART_HOLD"
    echo ""
    narrate "${LOOP_EVAL0} before training, ${CHART_AT_1000} after 1,000 steps, ${CHART_AT_3000} after 3,000: most of the gain came early."
    pause "$PAUSE_MED"
}

# =============================================================================
# Beat 7 — Closing card (loop-safe end frame)
# =============================================================================
beat7_closing() {
    echo ""
    step_header_bars "🎉" "Done: 3,000 GRPO Steps, Every Rollout Served by Dynamo"
    echo -e "   ${PROMPT}${BOLD}Slime trains. Dynamo serves. New weights every step. 🔁${NC}"
    echo ""
    hold "$CLOSING_HOLD"
}

# =============================================================================
# Main
# =============================================================================
main() {
    cursor_show
    trap 'cursor_show' EXIT
    beat0_intro
    beat1_stage_data
    beat2_serve_rollouts
    beat3_custom_functions
    beat4_rayjob
    beat5_rl_loop
    beat6_chart
    beat7_closing
}

main "$@"
