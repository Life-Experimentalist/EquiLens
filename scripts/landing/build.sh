#!/bin/sh
# Bundles the landing page's three.js scene into public/assets and points index.html at it.
# The file name carries a content hash because /assets/* is cached as immutable.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
(cd "$tmp" && npm install --silent --no-audit --no-fund three@0.188.0 esbuild@0.25)
cp scripts/landing/scene.js scripts/landing/flight.js "$tmp/"
"$tmp/node_modules/.bin/esbuild" "$tmp/scene.js" --bundle --minify --format=esm --target=es2020 --legal-comments=eof --outfile="$tmp/out.js"
hash=$(sha256sum "$tmp/out.js" | cut -c1-8)
rm -f public/assets/scene-*.js
cp "$tmp/out.js" "public/assets/scene-$hash.js"
sed -i "s#assets/scene-[0-9a-z]*\.js#assets/scene-$hash.js#" public/index.html
rm -rf "$tmp"
echo "public/assets/scene-$hash.js"
