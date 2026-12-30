#!/usr/bin/env bash
# Builds FightRecorder.jar into the plugins folder of a Paper 1.21.11 server that has been started once.
# usage: ./build.sh <server folder>   (needs a JDK 21+; restart the server afterwards)
set -euo pipefail
server="$(cd "${1:?usage: ./build.sh <server folder>}" && pwd)"
cd "$(dirname "$0")"
out="$(mktemp -d)"; trap 'rm -r "$out"' EXIT
javac --release 21 -Xlint:-options -cp "$(find "$server/libraries" -name '*.jar' | tr '\n' ':')" -d "$out" src/*.java
cp plugin.yml "$out/"
jar cf "$server/plugins/FightRecorder.jar" -C "$out" .
echo "built $server/plugins/FightRecorder.jar"
