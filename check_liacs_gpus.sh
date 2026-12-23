#!/usr/bin/env bash
set -u

HOSTS=(
  carbonite.liacs.nl
  dimeritium.liacs.nl
  duranium.liacs.nl
  orichalcum.liacs.nl
  tiberium.liacs.nl
  tritanium.liacs.nl
  vibranium.liacs.nl
)

QUERY='nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits'

printf '%-22s %3s  %-28s %6s  %17s  %5s\n' \
  "HOST" "GPU" "MODEL" "UTIL" "VRAM (used/total)" "TEMP"
printf '%s\n' "-------------------------------------------------------------------------------------------"

for host in "${HOSTS[@]}"; do
  err_file=$(mktemp)
  if out=$(ssh -o ConnectTimeout=5 "$host" "$QUERY" 2>"$err_file"); then
    first=1
    while IFS=',' read -r idx name util mem_used mem_total temp; do
      [[ -z "$idx" ]] && continue
      idx="${idx#"${idx%%[![:space:]]*}"}"; idx="${idx%"${idx##*[![:space:]]}"}"
      name="${name#"${name%%[![:space:]]*}"}"; name="${name%"${name##*[![:space:]]}"}"
      util="${util#"${util%%[![:space:]]*}"}"; util="${util%"${util##*[![:space:]]}"}"
      mem_used="${mem_used#"${mem_used%%[![:space:]]*}"}"; mem_used="${mem_used%"${mem_used##*[![:space:]]}"}"
      mem_total="${mem_total#"${mem_total%%[![:space:]]*}"}"; mem_total="${mem_total%"${mem_total##*[![:space:]]}"}"
      temp="${temp#"${temp%%[![:space:]]*}"}"; temp="${temp%"${temp##*[![:space:]]}"}"

      label="$host"
      (( first )) || label=""
      first=0

      printf '%-22s %3s  %-28s %5s%%  %7s/%-7s MB  %4sC\n' \
        "$label" "$idx" "${name:0:28}" "$util" "$mem_used" "$mem_total" "$temp"
    done <<< "$out"
  else
    err_line=$(grep -vE '^[[:space:]#*=-]*$' "$err_file" | tail -n 1 || true)
    printf '%-22s  ERROR: %s\n' "$host" "${err_line:-failed}"
  fi
  rm -f "$err_file"
done
