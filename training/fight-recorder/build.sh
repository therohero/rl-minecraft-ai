#!/usr/bin/env bash
# Builds FightRecorder.jar into the plugins folder of a Paper 26.4.1 server that has been started once.
# usage: ./build.sh <server folder>   (needs a JDK 25+; restart the server afterwards)
set -euo pipefail
server="$(cd "${1:?usage: ./build.sh <server folder>}" && pwd)"
cd "$(dirname "$0")"
out="$(mktemp -d)"; trap 'rm -r "$out"' EXIT
javac --release 25 -Xlint:-options -cp "$(find "$server/libraries" -name '*.jar' | tr '\n' ':')" -d "$out" src/*.java
cp plugin.yml "$out/"
jar cf "$server/plugins/FightRecorder.jar" -C "$out" .
echo "built $server/plugins/FightRecorder.jar"
