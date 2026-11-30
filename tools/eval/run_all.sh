#!/usr/bin/env bash
# Runs every Arena v2 experiment sequentially. Usage (Git Bash, from echo_entity): tools/eval/run_all.sh [outRoot] [initScript]
# Writes <outRoot>/<name>/<variant>.rounds.csv + .curve.csv, then prints curves.py tables to <outRoot>/<name>.txt.
set -e
export MSYS_NO_PATHCONV=1
export JAVA_HOME="${JAVA_HOME:-C:/Program Files/Eclipse Adoptium/jdk-21.0.11.10-hotspot}"
OUT="${1:-build/arena/v2}"; INIT=(); [ -n "$2" ] && INIT=(-I "$2")
mkdir -p "$OUT"
for n in ${ONLY:-g4 g4b g5a g5b g5b2 g5c g5d g5d2 player}; do
  ./gradlew.bat -q "${INIT[@]}" ":arena:campaign" --args="configs/arena/$n.json $OUT/$n"
  python tools/eval/curves.py "$OUT/$n" --block=20 > "$OUT/$n.txt"
done
